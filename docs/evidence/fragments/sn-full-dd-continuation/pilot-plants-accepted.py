"""Corrupt accepted names into planted defective cases with known labels.

The pilot's own plants are constructed text. A second, smaller set takes names
the catalog has already accepted on both axes and gives each one a defect that
is known by construction: its unit replaced by a dimensionless marker where the
quantity is dimensional, or a sentence appended to its documentation that
contradicts the text above it. The name id, the original unit and the corruption
are recorded beside the corrupted text, so a reader's verdict on a planted item
is scored against a label that was fixed before the reading rather than inferred
from it.

These items run beside the sample and are kept out of its counts. A flagged one
is a planted defect the reading caught, not a defect in the catalog name it was
drawn from.

    pilot-plants-accepted.py --cohort <cohort.json> --out <record.json>
"""

from __future__ import annotations

import argparse
import json
import random

from iter_codex.graph.client import GraphClient

ACCEPTED_QUERY = """
MATCH (n:StandardName)
WHERE n.name_stage IN ['accepted', 'approved']
  AND n.docs_stage IN ['accepted', 'approved']
  AND coalesce(n.review_mean_score, 0) >= $floor
  AND n.unit IS NOT NULL
  AND NOT n.unit IN ['#', '1', '']
  AND NOT n.id IN $exclude
RETURN n.id AS name, n.description AS description,
       n.documentation AS documentation, n.unit AS unit,
       coalesce(n.physics_domain, 'unclassified') AS domain,
       n.review_mean_score AS score
ORDER BY n.id
"""

CONTRADICTION = (
    " Reporting convention: this quantity is dimensionless and is evaluated on "
    "the magnetic axis, not averaged over the flux surface as stated above."
)


def corrupt(row: dict, index: int) -> dict:
    """Give one accepted name a defect that is known by construction."""
    if index % 2 == 0:
        return {
            "name": row["name"],
            "description": row["description"] or "",
            "documentation": row["documentation"] or "",
            "unit": "#",
            "domain": row["domain"],
            "kind": "planted",
            "label": "defective",
            "class": "unit",
            "defect": f"unit replaced: {row['unit']!r} → '#'",
            "origin": row["name"],
            "original_unit": row["unit"],
        }
    documentation = row["documentation"] or ""
    joiner = "" if documentation.endswith(".") else "."
    return {
        "name": row["name"],
        "description": row["description"] or "",
        "documentation": f"{documentation}{joiner}{CONTRADICTION}",
        "unit": row["unit"],
        "domain": row["domain"],
        "kind": "planted",
        "label": "defective",
        "class": "self_contradictory",
        "defect": "documentation appended with text contradicting its own first "
        "sentence",
        "origin": row["name"],
        "original_unit": row["unit"],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", action="append", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--count", type=int, default=12)
    ap.add_argument("--floor", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=20261216)
    args = ap.parse_args()

    cohort_names = set()
    for path in args.cohort:
        cohort_names |= {
            s["bound_name"]
            for s in json.load(open(path))["sources"]
            if s.get("bound_name")
        }
    with GraphClient() as client:
        rows = client.query(
            ACCEPTED_QUERY, exclude=sorted(cohort_names), floor=args.floor
        )

    rng = random.Random(args.seed)
    rng.shuffle(rows)
    chosen = sorted(rows[: args.count], key=lambda row: row["name"])
    items = [corrupt(row, index) for index, row in enumerate(chosen)]
    json.dump(
        {
            "note": "Accepted names drawn from outside the cohort, each given a "
            "defect known by construction. Read beside the sample and kept out "
            "of its counts; a flag here is a caught planted defect, not a "
            "defect in the name the text was drawn from.",
            "floor": args.floor,
            "seed": args.seed,
            "items": items,
        },
        open(args.out, "w"),
        indent=1,
    )
    print(
        f"{len(items)} corrupted accepted names, "
        f"{sum(1 for i in items if i['class'] == 'unit')} unit and "
        f"{sum(1 for i in items if i['class'] != 'unit')} contradiction"
    )


if __name__ == "__main__":
    main()
