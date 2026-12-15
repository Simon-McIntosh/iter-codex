"""Collect everything the ruling page needs about the sixteen disputed folds.

For each pair: both records as they stood immediately before the fold (from the
change ledger's own before/after account), both records as they stand now, the
deciding readers' verdicts, the third reader's verdict and the criterion its
role is defined by, and what each sanctioned reversal attempt returned.

Usage: python collect_disputed.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

REPO = (
    "/home/ITER/mcintos/Code/.reckon-worktrees/imas-codex-c994bf55fb01/"
    "8e9b786c-8f70-45d3-84a7-c3ef3b0fb3f3/names-follow-the-rules-s12"
)
sys.path.insert(0, REPO)
from iter_codex.graph.client import GraphClient  # noqa: E402

WORK = Path(__file__).resolve().parent
DATA = Path(os.environ.get("SN_FOLD_WORK", str(WORK)))
FRAGMENT = Path(REPO) / "docs/evidence/fragments/names-follow-the-rules"
ORDER = {"A": 0, "B": 1}
LIVE_FIELDS = (
    "name_stage",
    "description",
    "documentation",
    "unit",
    "physics_domain",
    "kind",
    "source_paths",
)


def live(gc: GraphClient, name: str) -> dict:
    rows = gc.query(
        "MATCH (n:StandardName {id:$id}) "
        "OPTIONAL MATCH (src:StandardNameSource)-[:PRODUCED_NAME]->(n) "
        "RETURN properties(n) AS p, "
        "collect(DISTINCT {id: src.source_id, type: src.source_type, "
        "status: src.status}) AS sources",
        id=name,
    )
    if not rows:
        return {"missing": True}
    props = rows[0]["p"]
    out = {k: props.get(k) for k in LIVE_FIELDS}
    sources = [s for s in rows[0]["sources"] if s.get("id")]
    out["dd_sources"] = sorted(
        s["id"] for s in sources if s.get("type") == "dd" and s.get("status") != "stale"
    )
    out["other_sources"] = sorted(
        f"{s['type']}:{s['id']}" for s in sources if s.get("type") != "dd"
    )
    return out


def prior(props: dict, sources: list[dict], name: str) -> dict:
    bound = []
    for src in sources:
        for binding in src.get("bindings") or []:
            if binding.get("target_id") == name:
                path = src.get("id") or ""
                bound.append(
                    {
                        "source_id": path,
                        "source_type": (src.get("properties") or {}).get("source_type"),
                        "status": (src.get("properties") or {}).get("status"),
                    }
                )
    return {
        "name_stage": props.get("name_stage"),
        "description": props.get("description"),
        "documentation": props.get("documentation"),
        "unit": props.get("unit"),
        "physics_domain": props.get("physics_domain"),
        "kind": props.get("kind"),
        "source_paths": list(props.get("source_paths") or []),
        "primary_source_path": props.get("source_path"),
        "bound_sources": bound,
    }


def refusal_text(attempt: dict) -> str:
    text = attempt.get("output") or ""
    for line in text.splitlines():
        if line.startswith("Error:"):
            return line[len("Error:") :].strip()
    return text.strip().splitlines()[-1] if text.strip() else ""


def main() -> None:
    disputed = json.loads((DATA / "disputed-folds.json").read_text())
    applied = json.loads((DATA / "folds-applied.json").read_text())
    attempts = json.loads((DATA / "revert-attempts.json").read_text())
    readings = json.loads((DATA / "folds-reading.json").read_text())["pairs"]
    third = json.loads((DATA / "fold-decision-readings.json").read_text())
    third_rows = {(r["left"], r["right"]): r for r in third["pairs"]}
    by_pair = {(p["old"], p["into"]): p for p in applied["pairs"]}
    attempt_by_pair = {(p["old"], p["into"]): p for p in attempts["pairs"]}
    reading_by_pair = {(p["old"], p["into"]): p for p in readings}

    gc = GraphClient()
    rows = []
    for row in sorted(disputed, key=lambda r: (ORDER[r["stratum"]], r["old"])):
        old, into = row["old"], row["into"]
        change_id = by_pair[(old, into)]["write"]["change_id"]
        reason = json.loads(
            gc.query(
                "MATCH (c:StandardNameChange {id:$id}) RETURN c.reason AS r",
                id=change_id,
            )[0]["r"]
        )
        before = reason["before"]
        old_now, into_now = live(gc, old), live(gc, into)
        lineage = gc.query(
            "MATCH (t:StandardName {id:$into})-[r:REFINED_FROM]->"
            "(o:StandardName {id:$old}) RETURN count(r) AS n, "
            "collect(properties(r))[0] AS props",
            old=old,
            into=into,
        )
        reading = (
            reading_by_pair.get((old, into)) or reading_by_pair.get((into, old)) or {}
        )
        thirdrow = third_rows.get((old, into)) or third_rows.get((into, old)) or {}
        role = thirdrow.get("role") or row["role"]
        rows.append(
            {
                "series": row["series"] if "series" in row else None,
                "old": old,
                "into": into,
                "stratum": row["stratum"],
                "change_id": change_id,
                "folded_at": reason.get("before", {})
                .get("old_properties", {})
                .get("updated_at"),
                "fold_run_id": reason.get("run_id"),
                "change_operation": gc.query(
                    "MATCH (c:StandardNameChange {id:$id}) RETURN c.changed_at AS t",
                    id=change_id,
                )[0]["t"],
                "old_before": prior(before["old_properties"], before["sources"], old),
                "into_before": prior(
                    before["target_properties"], before["sources"], into
                ),
                "old_now": old_now,
                "into_now": into_now,
                "lineage": {
                    "edges_now": lineage[0]["n"] if lineage else 0,
                    "properties": (lineage[0]["props"] if lineage else None),
                    "as_written": (reason.get("expected_after") or {}).get("lineage"),
                },
                "deciding_readers": [
                    {
                        "model": r.get("model"),
                        "one_quantity": r.get("one_quantity"),
                        "kept_conforms": r.get("kept_conforms"),
                        "retired_conforms": r.get("retired_conforms"),
                    }
                    for r in reading.get("readings") or []
                ],
                "third_reader": {
                    "reader": third.get("reader"),
                    "role": role,
                    "label": thirdrow.get("label"),
                    "probability": thirdrow.get("probability"),
                    "criterion": (third.get("criteria") or {}).get(role),
                },
                "attempts": [
                    {
                        "command": " ".join(a["command"]),
                        "exit": a["exit"],
                        "refusal": refusal_text(a),
                        "log": a["log"],
                    }
                    for a in attempt_by_pair[(old, into)]["attempts"]
                ],
                "restore_apply": attempt_by_pair[(old, into)]["restore_apply"],
            }
        )
    for index, row in enumerate(rows, 1):
        row["series"] = index

    out = FRAGMENT / "disputed-folds-for-ruling.json"
    out.write_text(
        json.dumps(
            {
                "question": (
                    "Sixteen folds the third blind reader separates from the "
                    "fifty-three the duplicate-detection round applied. Every "
                    "reversal each sanctioned verb offers was dry-run; all "
                    "were refused, so the graph is unchanged."
                ),
                "folded_total": third.get("folded_total"),
                "disputed": len(rows),
                "strata": {
                    s: sum(1 for r in rows if r["stratum"] == s)
                    for s in ("A", "B", "C")
                },
                "third_reader": third.get("reader"),
                "third_reader_threshold": third.get("threshold"),
                "criteria": third.get("criteria"),
                "pairs": rows,
            },
            indent=1,
            default=str,
        )
    )
    print(f"wrote {out} ({out.stat().st_size} bytes, {len(rows)} pairs)")


if __name__ == "__main__":
    main()
