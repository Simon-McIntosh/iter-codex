"""Count the names the pilot changed, inside the cohort and outside it.

The pilot's scope is its cohort. Every change event recorded since the pilot
began is read back with the name it touched and the operation it recorded, and
the names are split by whether the pilot's cohort owns them. A name outside the
cohort that carries a text-changing operation is a scope breach and is listed.

One class of outside event is expected and must be stated rather than hidden:
the sanctioned restoration of admissions that produced no candidate re-returns
admissions on names whose attempts a provider refusal had charged. It rewrites
no name, description or documentation, and every name it touched here was
damaged by this pilot's own runs. Those names are counted and listed with the
operation that proves what the event changed.

    pilot-scope.py --outcomes <outcomes.json> --since <iso> --out <record.json>
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter

from iter_codex.graph.client import GraphClient

# An admission is charged against a text fingerprint rather than a name, so a
# pool event's ``from_name`` is a 64-digit hex digest for every name that has
# never been composed. Those are counted apart from names.
FINGERPRINT = re.compile(r"[0-9a-f]{64}")

CHANGES = """
MATCH (c:StandardNameChange)
WHERE c.changed_at > datetime($since)
RETURN c.id AS id, c.operation AS operation, c.from_name AS from_name,
       c.to_name AS to_name, c.origin AS origin, c.reason AS reason,
       toString(c.changed_at) AS at
"""

# Operations that rewrite the stored name, description or documentation. Every
# other operation records a claim, an admission or a status move.
TEXT_OPERATIONS = {
    "rename",
    "edit",
    "edit_name",
    "edit_docs",
    "supersede",
    "reverse_fold",
    "fold",
    "harmonize",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outcomes", action="append", required=True)
    ap.add_argument("--since", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cohort_names = set()
    cohort_paths = set()
    for path in args.outcomes:
        record = json.load(open(path))
        cohort_paths |= {s["path"] for s in record["sources"]}
        cohort_names |= {s["name_id"] for s in record["sources"] if s.get("name_id")}

    with GraphClient() as client:
        rows = client.query(CHANGES, since=args.since)

    inside = Counter()
    outside = Counter()
    outside_names = Counter()
    outside_rows = []
    text_breaches = []
    for row in rows:
        names = {n for n in (row["from_name"], row["to_name"]) if n}
        op = row["operation"] or "unrecorded"
        for name in names:
            if name in cohort_names:
                inside[op] += 1
            else:
                outside[op] += 1
                outside_names[name] += 1
                outside_rows.append(
                    {
                        "name": name,
                        "operation": op,
                        "origin": row["origin"],
                        "reason": (row["reason"] or "")[:160],
                        "at": row["at"],
                    }
                )
                if op in TEXT_OPERATIONS:
                    text_breaches.append(outside_rows[-1])

    record = {
        "since": args.since,
        "cohort_sources": len(cohort_paths),
        "cohort_names": len(cohort_names),
        "events": len(rows),
        "inside_cohort": {
            "events": sum(inside.values()),
            "by_operation": dict(inside.most_common()),
        },
        "outside_cohort": {
            "events": sum(outside.values()),
            "distinct_names": len(
                {n for n in outside_names if not FINGERPRINT.fullmatch(n)}
            ),
            "distinct_fingerprints": len(
                {n for n in outside_names if FINGERPRINT.fullmatch(n)}
            ),
            "by_operation": dict(outside.most_common()),
            "text_changes": len(text_breaches),
            "text_change_rows": text_breaches[:200],
            "rows": [
                row for row in outside_rows if not FINGERPRINT.fullmatch(row["name"])
            ][:400],
        },
        "scope_held": not text_breaches,
    }
    json.dump(record, open(args.out, "w"), indent=1)
    print(
        json.dumps(
            {
                "inside": record["inside_cohort"]["events"],
                "outside": record["outside_cohort"]["events"],
                "outside_names": record["outside_cohort"]["distinct_names"],
                "outside_text_changes": record["outside_cohort"]["text_changes"],
                "scope_held": record["scope_held"],
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
