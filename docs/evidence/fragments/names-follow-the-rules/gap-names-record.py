"""Assemble the section's evidence record from the arms, analysis and endings.

The two reading arms carry a full verdict per name and reader; the committed
record keeps the per-name verdicts and the summary statistics, and leaves the
arm files as the reproducible inputs the three producer scripts write. The
grammar snapshot, the pinned package version, the pipeline's attempt bound and
the two suite summaries are read at assembly so the record states the state it
was measured in rather than a remembered one.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import re
import tomllib
from pathlib import Path

SUITE_LINE = re.compile(
    r"^(?:==\s*)?(?P<counts>\d+ (?:failed|passed).*?) in [\d.]+s", re.MULTILINE
)

# The disagreement reading is a property of the reader pair, not a threshold a
# population of this size can meet or fail, so it is recorded with the ruling
# that settles how to read it.
DISAGREEMENT_RULING = {
    "ruled_by": (
        "coordinator, under the lead's standing delegation of edge cases "
        "(digested to the lead)"
    ),
    "ruling": (
        "the 15 percent reader-disagreement gate is a property of the reader "
        "pair measured at population scale, where the same pair read 12.8 "
        "percent over 3139 names. At 37 and 103 names every Wilson 95 percent "
        "interval contains the bar, including the reading taken before this "
        "section wrote anything, so the gate is neither shown met nor shown "
        "failed here and does not block. The section's consequence attaches to "
        "the paired interval, which excludes zero on both readers, and the "
        "negative control includes zero."
    ),
    "open_to_lead_overrule": True,
    "reading_kept_in_full": "reader_disagreement",
}


def suite_summary(path: Path) -> dict:
    text = path.read_text()
    matches = list(SUITE_LINE.finditer(text))
    exit_line = re.search(r"^EXIT=(\d+)$", text, re.MULTILINE)
    return {
        "log": path.name,
        "summary": matches[-1].group("counts") if matches else None,
        "exit": int(exit_line.group(1)) if exit_line else None,
        "failures": sorted(
            line.split(" ", 1)[1].strip()
            for line in text.splitlines()
            if line.startswith("FAILED ")
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--before", required=True, type=Path)
    parser.add_argument("--after", required=True, type=Path)
    parser.add_argument("--analysis", required=True, type=Path)
    parser.add_argument("--endings", required=True, type=Path)
    parser.add_argument("--suite-base", required=True, type=Path)
    parser.add_argument("--suite-after", required=True, type=Path)
    parser.add_argument("--graph-writes", required=True, type=Path)
    parser.add_argument(
        "--since",
        required=True,
        help="ISO instant this node's pipeline runs start at, for the spend ledger",
    )
    parser.add_argument(
        "--discarded-arm-spend",
        type=float,
        default=0.0,
        help="cost of a reading arm run that was discarded and re-run",
    )
    parser.add_argument("--spend-ceiling", type=float, default=15.0)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    from iter_codex.graph.client import GraphClient

    before = json.loads(args.before.read_text())
    after = json.loads(args.after.read_text())
    analysis = json.loads(args.analysis.read_text())
    endings = json.loads(args.endings.read_text())
    endings_by_name = {row["name"]: row for row in endings["names"]}

    pyproject = tomllib.loads(Path("pyproject.toml").read_text())
    rotations = pyproject["tool"]["iter-codex"]["sn"]["refine-rotations"]

    with GraphClient() as gc:
        snapshot = gc.query(
            "MATCH (g:ISNGrammarVersion {active: true}) "
            "RETURN g.version AS version, g.content_digest AS digest"
        )
    snapshot = dict(snapshot[0]) if snapshot else {}
    with GraphClient() as gc:
        ledger = gc.query(
            "MATCH (r:SNRun) WHERE r.created_at >= datetime($since) "
            "OPTIONAL MATCH (c:LLMCost {run_id: r.id}) "
            "WITH r, sum(coalesce(c.llm_cost, 0.0)) AS cost "
            "RETURN count(r) AS runs, round(sum(cost), 4) AS spend",
            since=args.since,
        )
    ledger = dict(ledger[0]) if ledger else {"runs": 0, "spend": 0.0}

    after_by_key = {(row["group"], row["key"]): row for row in after["records"]}
    rows: list[dict] = []
    for record in before["records"]:
        partner = after_by_key.get((record["group"], record["key"]))
        if partner is None:
            continue
        row = {
            "name": record["key"],
            "group": record["group"],
            "read_as_after": partner["arm_name"],
            "before": {
                reader: (record.get(reader) or {}).get("result")
                for reader in ("chat", "whole")
            },
            "after": {
                reader: (partner.get(reader) or {}).get("result")
                for reader in ("chat", "whole")
            },
        }
        ending = endings_by_name.get(record["key"])
        if record["group"] == "control":
            row["population"] = "control"
        elif ending is not None and ending.get("decided_spelling") != record["key"]:
            row["population"] = "attempted"
        else:
            row["population"] = "unchanged"
        if ending is not None:
            row["ending"] = ending["ending"]
            row["decision"] = ending["decision"]
            row["decision_outcome"] = ending["decision_outcome"]
            row["decided_spelling"] = ending.get("decided_spelling")
            for key in (
                "live_identity",
                "last_spelling",
                "stop_stage",
                "attempts",
                "score",
            ):
                if key in ending:
                    row[key] = ending[key]
        rows.append(row)

    arm_spend = analysis["spend_usd"]["total"]
    record = {
        "schema": "gap-names-regenerated/1",
        "node": before["node"],
        "rules_version": before["rules_version"],
        "pin": {
            "package": "imas-standard-names",
            "declared": [
                line
                for line in pyproject["project"]["dependencies"]
                if "imas-standard-names" in line
            ],
            "installed": importlib.metadata.version("imas-standard-names"),
        },
        "grammar_snapshot": snapshot,
        "attempt_bound": {"refine_rotations": rotations},
        "arms": analysis["arms"],
        "paired": analysis["paired"],
        "reader_disagreement": analysis["disagreement"],
        "reader_disagreement_ruling": DISAGREEMENT_RULING,
        "counts_by_result": analysis["counts_by_result"],
        "endings": {
            "counts": endings["counts"],
            "population": endings["population"],
        },
        "names": rows,
        "suite": {
            "base": suite_summary(args.suite_base),
            "after": suite_summary(args.suite_after),
        },
        "graph_writes": args.graph_writes.read_text().splitlines(),
        "spend_usd": {
            "reading_arms": round(arm_spend, 4),
            "pipeline_runs": ledger["spend"],
            "pipeline_run_count": ledger["runs"],
            "discarded_arm": round(args.discarded_arm_spend, 4),
            "measured": round(
                arm_spend + ledger["spend"] + args.discarded_arm_spend, 4
            ),
            "ceiling": args.spend_ceiling,
            "pipeline_runs_source": (
                "sum of LLMCost.llm_cost over every SNRun created at or after "
                f"{args.since}, which in this window are this node's own runs"
            ),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=1) + "\n")
    print(
        json.dumps(
            {
                "names": len(rows),
                "spend": record["spend_usd"],
                "endings": record["endings"]["counts"],
                "suite_base": record["suite"]["base"]["summary"],
                "suite_after": record["suite"]["after"]["summary"],
            },
            indent=1,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
