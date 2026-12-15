"""Read back every disputed pair and assert the fold is exactly as it was left.

For each of the sixteen: the retired name is at ``superseded``, no DD source
produces it, the kept name still holds every source it held after the fold, and
the lineage edge the fold wrote is still the one and only edge from kept to
retired. Any pair that fails its assertion is printed and recorded, so a refusal
that wrote something anyway would surface here.

Usage: python verify_unchanged.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(
    0,
    "/home/ITER/mcintos/Code/.reckon-worktrees/"
    "imas-codex-c994bf55fb01/8e9b786c-8f70-45d3-84a7-"
    "c3ef3b0fb3f3/names-follow-the-rules-s12",
)
from iter_codex.graph.client import GraphClient  # noqa: E402

WORK = Path(__file__).resolve().parent
DATA = Path(os.environ.get("SN_FOLD_WORK", str(WORK)))
FRAGMENT = Path(
    "/home/ITER/mcintos/Code/.reckon-worktrees/"
    "imas-codex-c994bf55fb01/8e9b786c-8f70-45d3-84a7-"
    "c3ef3b0fb3f3/names-follow-the-rules-s12/docs/evidence/"
    "fragments/names-follow-the-rules"
)


def main() -> None:
    data = json.loads((FRAGMENT / "disputed-folds-for-ruling.json").read_text())
    applied = json.loads((DATA / "folds-applied.json").read_text())
    by_pair = {(p["old"], p["into"]): p for p in applied["pairs"]}
    gc = GraphClient()
    results = []
    for row in data["pairs"]:
        old, into = row["old"], row["into"]
        read = gc.query(
            "MATCH (o:StandardName {id:$old}), (t:StandardName {id:$into}) "
            "OPTIONAL MATCH (s:StandardNameSource {source_type:'dd'})"
            "-[:PRODUCED_NAME]->(o) "
            "WHERE s.status <> 'stale' "
            "OPTIONAL MATCH (t2:StandardName {id:$into})-[r:REFINED_FROM]->(o) "
            "OPTIONAL MATCH (k:StandardNameSource {source_type:'dd'})"
            "-[:PRODUCED_NAME]->(t) "
            "WHERE k.status <> 'stale' "
            "RETURN o.name_stage AS old_stage, t.name_stage AS kept_stage, "
            "count(DISTINCT s) AS sources_on_old, count(DISTINCT r) AS lineage, "
            "collect(DISTINCT k.source_id) AS kept_sources",
            old=old,
            into=into,
        )[0]
        expected_kept = sorted(
            (by_pair[(old, into)].get("verified") or {}).get("kept_sources") or []
        )
        holds = (
            read["old_stage"] == "superseded"
            and read["sources_on_old"] == 0
            and read["lineage"] == 1
            and read["kept_stage"] == "accepted"
            and sorted(read["kept_sources"]) == expected_kept
        )
        results.append(
            {
                "old": old,
                "into": into,
                "stratum": row["stratum"],
                "old_stage": read["old_stage"],
                "sources_on_old": read["sources_on_old"],
                "lineage_edges": read["lineage"],
                "kept_stage": read["kept_stage"],
                "kept_sources": sorted(read["kept_sources"]),
                "kept_sources_as_folded": expected_kept,
                "holds": holds,
            }
        )
        print(f"{row['series']:>2} {'holds' if holds else 'CHANGED'} {old}")

    out = DATA / "revert-verified.json"
    out.write_text(json.dumps({"pairs": results}, indent=1))
    failures = [r for r in results if not r["holds"]]
    print(f"{len(results) - len(failures)} of {len(results)} pairs unchanged -> {out}")
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
