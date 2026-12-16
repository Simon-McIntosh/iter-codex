"""Build the seeded, stratified pilot cohort for the full-DD continuation.

The cohort is drawn from the classes a live census assigns to the paths that
need work, stratified over those classes and over physics domains. It reads
only, and writes the cohort manifest beside itself so the same seed and the
same census reproduce it.

Usage:  python pilot-cohort.py --classes <classes.json> --out <cohort.json>
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

#: Names another node is reversing out of two folds; they and their sources are
#: kept out of the cohort so two writers never touch one record.
EXCLUDED_NAMES = {
    "first_local_tangential_coordinate_of_aperture",
    "first_local_tangential_coordinate_of_optical_element",
    "second_local_tangential_width_of_aperture",
    "second_local_tangential_width_of_optical_element",
}

SEED = 20261216

#: Source counts per class.  The documentation classes carry the bulk because a
#: name that is already accepted needs only its documentation written, which is
#: the cheapest route to the pilot's endpoint and the class the cohort must
#: reach most of all.  The name classes are sampled across every class the
#: census found so
#: the cohort covers the reasons a source can need work.
ALLOCATION = {
    "accepted_name_documentation_not_accepted": 140,
    "accepted_name_documentation_exhausted": 12,
    "extracted_awaiting_compose": 12,
    "writer_refused": 12,
    "name_below_acceptance_floor": 14,
    "name_awaiting_review": 14,
    "name_at_attempt_cap": 12,
    "vocabulary_gap": 12,
    "superseded_name": 6,
    "orphaned_source_binding": 1,
}

DOCS_CLASSES = {
    "accepted_name_documentation_not_accepted",
    "accepted_name_documentation_exhausted",
}


def stratified(pool: list[dict], n: int, rng: random.Random) -> list[dict]:
    """Take n members spread over domains, deterministic for a seed."""
    by_domain = defaultdict(list)
    for row in pool:
        by_domain[row["domain"]].append(row)
    for rows in by_domain.values():
        rng.shuffle(rows)
    domains = sorted(by_domain)
    taken: list[dict] = []
    depth = 0
    while len(taken) < n:
        added = False
        for domain in domains:
            if depth < len(by_domain[domain]) and len(taken) < n:
                taken.append(by_domain[domain][depth])
                added = True
        if not added:
            break
        depth += 1
    return taken


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--classes", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--exclude",
        action="append",
        default=[],
        help="a cohort record whose paths are already taken by an earlier wave",
    )
    ap.add_argument("--allocation", help="JSON object overriding the class allocation")
    ap.add_argument("--wave", default="one")
    args = ap.parse_args()

    taken_paths: set[str] = set()
    for path in args.exclude:
        taken_paths |= {
            s["path"] for s in json.loads(Path(path).read_text())["sources"]
        }
    allocation = (
        json.loads(Path(args.allocation).read_text()) if args.allocation else ALLOCATION
    )

    classes = json.loads(Path(args.classes).read_text())
    rows = classes["rows"]
    rng = random.Random(SEED)

    def excluded(row: dict) -> bool:
        if row["path"] in taken_paths:
            return True
        detail = row.get("detail") or {}
        name = detail.get("name_id") or ""
        if name in EXCLUDED_NAMES:
            return True
        return any(token in row["path"] for token in EXCLUDED_NAMES)

    by_class = defaultdict(list)
    for row in rows:
        if excluded(row):
            continue
        by_class[row["class"]].append(row)

    cohort = []
    for cls, n in allocation.items():
        pool = by_class.get(cls, [])
        for row in stratified(pool, min(n, len(pool)), rng):
            cohort.append(
                {
                    "path": row["path"],
                    "ids": row["ids"],
                    "domain": row["domain"],
                    "class": cls,
                    "bound_name": (row.get("detail") or {}).get("name_id"),
                    "arm": "docs" if cls in DOCS_CLASSES else "focus",
                }
            )

    record = {
        "seed": SEED,
        "population_total": classes["population"]["reported_total"],
        "class_counts": dict(
            sorted(
                (
                    (c, sum(1 for r in rows if r["class"] == c))
                    for c in {r["class"] for r in rows}
                ),
                key=lambda kv: -kv[1],
            )
        ),
        "wave": args.wave,
        "allocation": allocation,
        "cohort_size": len(cohort),
        "by_class": dict(
            sorted(
                (
                    (c, sum(1 for r in cohort if r["class"] == c))
                    for c in {r["class"] for r in cohort}
                ),
            )
        ),
        "by_domain": dict(
            sorted(
                (
                    (d, sum(1 for r in cohort if r["domain"] == d))
                    for d in {r["domain"] for r in cohort}
                ),
            )
        ),
        "sources": cohort,
    }
    Path(args.out).write_text(json.dumps(record, indent=1))
    print(
        json.dumps(
            {k: record[k] for k in ("cohort_size", "by_class", "by_domain")}, indent=1
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
