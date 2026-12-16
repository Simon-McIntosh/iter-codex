"""Classify how each of the 109 filed vocabulary-gap names ended.

Every name the imas-standard-names decision record decides with a spelling is
looked up in the graph after the regeneration: either the identity now carries
the decided spelling and is accepted, or it is listed with what its review
returned. Names whose decision left them unrepaired are listed with that
decision. The record is written as JSON beside the reading arms.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

DECISIONS = Path(
    "/home/ITER/mcintos/Code/imas-standard-names/docs/evidence/"
    "vocabulary-for-the-flagged-remainder/decisions.json"
)

LIVE_STAGES = {"accepted", "reviewed", "drafted", "pending"}

BLOCKED = {
    "field_line_fraction": (
        "sn edit --rename open_field_line_fraction plans cleanly but is refused at "
        "write time: the attached Data Dictionary path states a ratio of two "
        "quantities, and the refined-name guard admits only the literal token "
        "'ratio' for that stated operation, so a '_fraction' spelling can never be "
        "bound to it. The name stands accepted at its filed spelling."
    ),
}


def live_successor(gc, name: str) -> str | None:
    rows = gc.query(
        "MATCH (s:StandardName)-[:REFINED_FROM]->(o:StandardName {id: $name}) "
        "WHERE s.name_stage IN $stages "
        "RETURN s.id AS id ORDER BY s.reviewed_name_at DESC",
        name=name,
        stages=sorted(LIVE_STAGES),
    )
    return str(rows[0]["id"]) if rows else None


def node(gc, name: str) -> dict | None:
    rows = gc.query("MATCH (s:StandardName {id: $name}) RETURN s{.*} AS s", name=name)
    return dict(rows[0]["s"]) if rows else None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    from iter_codex.graph.client import GraphClient

    record = json.loads(DECISIONS.read_text())
    entries: list[dict] = []
    with GraphClient() as gc:
        for decision in record["decisions"]:
            if str(decision["id"]).startswith("planted"):
                continue
            outcome = decision["outcome"]
            for entry in decision.get("names") or []:
                name = entry["name"]
                spelling = entry.get("spelling")
                row: dict = {
                    "name": name,
                    "decision": decision["id"],
                    "decision_outcome": outcome,
                    "decided_spelling": spelling,
                }
                here = node(gc, name)
                if here is None:
                    row["ending"] = "absent"
                    entries.append(row)
                    continue
                stage = here.get("name_stage")
                row["stage_before_lookup"] = stage
                if not spelling:
                    # No spelling was decided. A name regenerated from its Data
                    # Dictionary source carries an accepted replacement linked by
                    # REFINED_FROM even though the decision record proposed none.
                    successor = live_successor(gc, name)
                    successor_node = node(gc, successor) if successor else None
                    if (
                        successor_node is not None
                        and successor_node.get("name_stage") == "accepted"
                    ):
                        row["live_identity"] = successor
                        row["ending"] = "repaired_accepted"
                        row["note"] = (
                            "no spelling was decided; the name was regenerated from "
                            "its Data Dictionary source and the replacement accepted"
                        )
                        entries.append(row)
                        continue
                if spelling and spelling != name:
                    successor = live_successor(gc, name)
                    at_spelling = node(gc, spelling)
                    successor_node = node(gc, successor) if successor else None
                    if (
                        at_spelling is not None
                        and at_spelling.get("name_stage") == "accepted"
                    ):
                        current, identity = at_spelling, spelling
                    elif (
                        successor_node is not None
                        and successor_node.get("name_stage") == "accepted"
                    ):
                        current, identity = successor_node, successor
                    elif at_spelling is not None:
                        current, identity = at_spelling, spelling
                    else:
                        current, identity = successor_node, successor
                    row["live_identity"] = identity
                    if current is not None and current.get("name_stage") == "accepted":
                        row["ending"] = "repaired_accepted"
                        if identity == name:
                            row["note"] = (
                                "the decided spelling was itself superseded back to "
                                "the filed spelling, which is accepted"
                            )
                    elif stage == "accepted" and at_spelling is not None:
                        row["ending"] = "already_at_spelling"
                        row["note"] = (
                            "the decided spelling was produced and then superseded "
                            "back to the filed spelling, which is accepted"
                        )
                    elif stage == "accepted":
                        row["ending"] = "blocked_at_write_guard"
                        row["last_spelling"] = name
                        row["reason"] = BLOCKED.get(name)
                    else:
                        row["ending"] = "not_accepted"
                        row["last_spelling"] = identity or name
                        filled = current or here
                        row["attempts"] = filled.get("refine_attempts")
                        row["stop_stage"] = filled.get("name_stage")
                        row["edit_status"] = filled.get("edit_status")
                        row["score"] = filled.get("reviewer_score_name")
                        row["reason"] = filled.get("reviewer_comments_name")
                    entries.append(row)
                    continue
                if stage == "accepted":
                    row["ending"] = (
                        "already_at_spelling"
                        if spelling in (None, name)
                        else "accepted_at_filed_spelling"
                    )
                elif outcome in {
                    "reject",
                    "needs a grammar slot",
                    "needs_a_grammar_slot",
                }:
                    row["ending"] = "left_by_imas_standard_names"
                elif outcome == "not a vocabulary gap":
                    row["ending"] = "handed_back"
                else:
                    row["ending"] = "not_accepted"
                    row["last_spelling"] = name
                    row["attempts"] = here.get("refine_attempts")
                    row["stop_stage"] = stage
                    row["edit_status"] = here.get("edit_status")
                    row["score"] = here.get("reviewer_score_name")
                    row["reason"] = here.get("reviewer_comments_name")
                entries.append(row)

    counts: dict[str, int] = {}
    for row in entries:
        counts[row["ending"]] = counts.get(row["ending"], 0) + 1
    output = {
        "schema": "gap-names-endings/1",
        "population": len(entries),
        "counts": dict(sorted(counts.items())),
        "names": entries,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=1) + "\n")
    print(json.dumps(output["counts"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
