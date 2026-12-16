"""Read the pilot cohort's end state and its measured cost out of the graph.

One reading, taken after the runs have stopped, of every cohort source: what it
produced, where its name and documentation stand, what it recorded when it
could not finish, and what the ledger charged for it. The outcome classes are
the ones the record has to account for, and every source lands in exactly one,
so the counts reconcile to the cohort size rather than to a residue someone has
to interpret.

Cost comes from the ledger rows that name the standard names, so it is measured
per name and then summed by the class the name's source belongs to, rather than
apportioned across classes by share of attempts.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict

from iter_codex.graph.client import GraphClient

ACCEPTED = {"accepted", "approved"}

SOURCE_QUERY = """
MATCH (sns:StandardNameSource)
WHERE sns.source_id IN $paths
OPTIONAL MATCH (sns)-[:PRODUCED_NAME]->(x:StandardName)
RETURN sns.source_id AS path, sns.status AS status, sns.last_error AS last_error,
       coalesce(sns.attempt_count, 0) AS attempts,
       x.id AS name_id, x.name_stage AS name_stage, x.docs_stage AS docs_stage,
       x.reviewer_score_name AS score_name, x.reviewer_score_docs AS score_docs,
       x.reviewer_comments_docs AS comments_docs, x.description AS description,
       x.documentation AS documentation, x.unit AS unit, x.physics_domain AS domain,
       x.generate_docs_count AS gen_docs, x.review_docs_count AS rev_docs,
       x.refine_docs_count AS ref_docs, x.docs_chain_length AS chain_docs,
       x.validation_status AS validation_status,
       coalesce(x.validation_issues, []) AS validation_issues,
       x.review_quorum_shortfall AS quorum_shortfall,
       x.edit_status AS edit_status, x.docs_review_quorum_shortfall AS docs_quorum
"""

GAP_QUERY = """
MATCH (sns:StandardNameSource)
WHERE sns.source_id IN $paths
OPTIONAL MATCH (sns)-[:HAS_STANDARD_NAME_VOCAB_GAP]->(vg:VocabGap)
RETURN sns.source_id AS path, collect(DISTINCT vg.token) AS gap_tokens,
       collect(DISTINCT vg.id) AS gap_ids
"""

COST_QUERY = """
MATCH (c:LLMCost)
WHERE c.llm_at > datetime($since) AND any(id IN c.standard_name_ids WHERE id IN $names)
RETURN c.llm_at AS at, c.run_id AS run_id, c.pool AS pool, c.llm_model AS model,
       c.llm_cost AS cost, c.standard_name_ids AS names
"""


def outcome_of(row: dict, gaps: dict, floor: float) -> tuple[str, str | None]:
    """Return (class, detail). Every row lands in exactly one class.

    Two holds are recorded by the pipeline as properties rather than as a
    ``name_stage``: a name the validation audit quarantined keeps its issue
    text in ``validation_issues``, and a name whose reviewer quorum never
    reached a verdict keeps the shortfall in ``review_quorum_shortfall``. Both
    keep the name out of the docs axis for good, so they are typed reasons in
    everything but storage location and are counted as such here. Quarantine is
    read first where both are set: it says the candidate text itself failed a
    gate, which is the more proximate cause than the verdict that never came.

    A name that carries an accepted name and an unfinished documentation is
    split by the state the pools left it in, because those states have distinct
    causes and only one of them is a judged rejection: ``pending`` is a state
    nothing selects (the docs-generation claim set admits ``accepted``,
    ``exhausted``, ``reviewed`` and ``drafted``), ``drafted`` is waiting for a
    review, and ``reviewed`` is a judged score that the passing pass did not
    promote. An open edit is read first: it holds a name out of the pools
    until the edit is applied.
    """
    ns, ds = row.get("name_stage"), row.get("docs_stage")
    if ns in ACCEPTED and ds in ACCEPTED:
        return "accepted_name_and_documentation", None
    if ns in ACCEPTED and ds is not None:
        if ds == "exhausted":
            return "documentation_attempts_exhausted", row.get("comments_docs")
        if row.get("edit_status") == "open":
            return "documentation_held_by_open_edit", f"docs_stage={ds}"
        if ds == "pending":
            return "documentation_never_claimed", f"chain={row.get('chain_docs')}"
        if ds == "drafted":
            return "documentation_awaiting_review", f"chain={row.get('chain_docs')}"
        if ds == "reviewed":
            score = row.get("score_docs")
            where = f"score={score} chain={row.get('chain_docs')}"
            if score is not None and score >= floor:
                return "documentation_reviewed_above_floor_not_promoted", where
            return "documentation_reviewed_below_floor", where
        return "documentation_not_accepted", ds
    if ns == "drafted":
        # A name the generator wrote that no reviewer has judged yet: the
        # review pool admits it, nothing in the run's pools held it, and the
        # docs axis cannot start until the review does. It is a distinct end
        # state from a name whose attempts ran out.
        return "name_awaiting_review", f"name_stage=drafted docs_stage={ds}"
    if ns == "exhausted":
        return "name_attempts_exhausted", row.get("comments_docs") or row.get(
            "last_error"
        )
    if ns == "superseded":
        return "superseded_name", None
    if gaps.get(row["path"], {}).get("gap_tokens"):
        tokens = [t for t in gaps[row["path"]]["gap_tokens"] if t]
        return "vocabulary_gap", ",".join(sorted(tokens)) or None
    if row.get("validation_status") == "quarantined":
        issues = [str(i) for i in row.get("validation_issues") or [] if i]
        return "name_quarantined_by_validation", issues[0] if issues else None
    if row.get("quorum_shortfall"):
        return "name_withheld_by_unresolved_review", row["quorum_shortfall"]
    if ns is not None:
        # A name below the floor that exhausted nothing and carries no hold is
        # stranded: nothing selects it again, so the stage it stopped at is the
        # record. The open-edit check comes first for the same reason as on the
        # docs axis -- an unapplied edit holds a name out of the pools.
        if row.get("edit_status") == "open":
            return "name_held_by_open_edit", f"name_stage={ns} docs_stage={ds}"
        if ns == "reviewed":
            return "name_reviewed_below_floor", (
                f"score={row.get('score_name')} name_stage=reviewed"
            )
    status = row.get("status")
    if status == "failed" and row.get("last_error"):
        return "failed_with_reason", row["last_error"]
    if ns is None:
        return "no_name", status
    return "neither", f"name_stage={ns} docs_stage={ds} status={status}"


def refuse_untyped(sources: list[dict]) -> None:
    """Refuse to write a record while any cohort source carries no typed reason.

    A source with no outcome is a defect in the reading, not one more bucket:
    without this the census would report a residue as an outcome class, and a
    zero would be a class nobody counted. The share this record quotes for
    "neither" is therefore a counted zero, and the script exits non-zero naming
    the sources when it is not.
    """
    untyped = [
        s["path"] for s in sources if not s.get("outcome") or s["outcome"] == "neither"
    ]
    if untyped:
        raise SystemExit(
            f"{len(untyped)} cohort source(s) carry no typed outcome: "
            + ", ".join(untyped[:20])
            + (" ..." if len(untyped) > 20 else "")
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", action="append", required=True)
    ap.add_argument("--since", required=True, help="ISO start of the pilot's spend")
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--acceptance-floor",
        type=float,
        default=0.85,
        help="the acceptance floor the runs were started with, on both axes",
    )
    args = ap.parse_args()

    sources_by_path: dict[str, dict] = {}
    for name in args.cohort:
        for source in json.load(open(name))["sources"]:
            sources_by_path.setdefault(source["path"], source)
    cls = {path: source["class"] for path, source in sources_by_path.items()}
    paths = list(cls)
    with GraphClient() as client:
        rows = client.query(SOURCE_QUERY, paths=paths)
        gap_rows = client.query(GAP_QUERY, paths=paths)
    gaps = {r["path"]: r for r in gap_rows}

    by_path: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_path[row["path"]].append(row)

    sources, outcome_counts, class_outcomes = [], Counter(), defaultdict(Counter)
    names = []
    for path in paths:
        variants = by_path[path] or [{"path": path}]
        # A path bound to several names is judged by its best end state: the
        # source produced an accepted name and documentation if any binding did.
        ranked = sorted(
            (outcome_of(r, gaps, args.acceptance_floor) for r in variants),
            key=lambda o: (o[0] != "accepted_name_and_documentation", o[0]),
        )
        outcome, detail = ranked[0]
        bound = next(
            (r for r in variants if r.get("name_id")),
            variants[0],
        )
        outcome_counts[outcome] += 1
        class_outcomes[cls[path]][outcome] += 1
        if bound.get("name_id"):
            names.append(bound["name_id"])
        sources.append(
            {
                "path": path,
                "class": cls[path],
                "outcome": outcome,
                "detail": detail,
                "name_id": bound.get("name_id"),
                "name_stage": bound.get("name_stage"),
                "docs_stage": bound.get("docs_stage"),
                "score_name": bound.get("score_name"),
                "score_docs": bound.get("score_docs"),
                "gen_docs": bound.get("gen_docs"),
                "rev_docs": bound.get("rev_docs"),
                "status": bound.get("status"),
                "chain_docs": bound.get("chain_docs"),
                "edit_status": bound.get("edit_status"),
                "validation_status": bound.get("validation_status"),
                "held_by": "quarantine"
                if bound.get("validation_status") == "quarantined"
                else ("unresolved_review" if bound.get("quorum_shortfall") else None),
            }
        )

    refuse_untyped(sources)

    names = sorted({n for n in names if n})
    with GraphClient() as client:
        cost_rows = client.query(COST_QUERY, since=args.since, names=names)
    name_class = {}
    name_paths: dict[str, list[str]] = {}
    for s in sources:
        if s["name_id"]:
            name_class.setdefault(s["name_id"], []).append(s["class"])
            name_paths.setdefault(s["name_id"], []).append(s["path"])
    class_cost, total_cost, by_pool = Counter(), 0.0, Counter()
    source_cost: dict[str, float] = defaultdict(float)
    for row in cost_rows:
        total_cost += row["cost"] or 0.0
        by_pool[row["pool"]] += row["cost"] or 0.0
        pairs = sorted(
            {
                (name, klass)
                for name in set(row["names"] or [])
                for klass in name_class.get(name, [])
            }
        )
        share = (row["cost"] or 0.0) / max(1, len(pairs))
        for _, klass in pairs:
            class_cost[klass] += share
        name_share = (row["cost"] or 0.0) / max(1, len(set(row["names"] or [])))
        for name in set(row["names"] or []):
            paths_of = name_paths.get(name, [])
            for path in paths_of:
                source_cost[path] += name_share / max(1, len(paths_of))

    record = {
        "cohort_files": [str(name) for name in args.cohort],
        "cohort_size": len(paths),
        "since": args.since,
        "outcomes": dict(outcome_counts),
        "by_class": {k: dict(v) for k, v in sorted(class_outcomes.items())},
        "cost": {
            "total": round(total_cost, 6),
            "by_class": {k: round(v, 6) for k, v in sorted(class_cost.items())},
            "by_pool": {k: round(v, 6) for k, v in sorted(by_pool.items())},
            "rows": len(cost_rows),
            "per_source": {
                path: round(source_cost.get(path, 0.0), 6) for path in paths
            },
        },
        "sources": sources,
    }
    json.dump(record, open(args.out, "w"), indent=1)
    print(
        json.dumps(
            {k: record[k] for k in ("cohort_size", "outcomes", "cost")}, indent=1
        )
    )


if __name__ == "__main__":
    main()
