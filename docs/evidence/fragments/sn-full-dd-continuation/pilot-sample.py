"""Draw the pilot's blind-reading sample and the planted sound items.

The sample is every cohort source that ended with an accepted name and accepted
documentation, with the text a reader judges. All of them are read, not a
subset: the cohort was sized so that reading all of its accepted names gives the
interval bound, and a further subsample would only widen it.

The planted sound items are accepted names from outside the cohort, drawn with
the same seed from the highest-scoring accepted names, so a reader's
false-alarm rate is measured against text the pipeline believes is sound. A
name that is in fact defective and is flagged counts as a false alarm, which
makes the rate an upper bound rather than a flattering one.
"""

from __future__ import annotations

import argparse
import json
import random

from iter_codex.graph.client import GraphClient

SAMPLE_QUERY = """
MATCH (sns:StandardNameSource)-[:PRODUCED_NAME]->(x:StandardName)
WHERE sns.source_id IN $paths
  AND x.name_stage IN ['accepted', 'approved']
  AND x.docs_stage IN ['accepted', 'approved']
RETURN sns.source_id AS path, x.id AS name, x.description AS description,
       x.documentation AS documentation, x.unit AS unit,
       coalesce(x.physics_domain, 'unclassified') AS domain,
       x.review_mean_score AS score
"""

SOUND_QUERY = """
MATCH (x:StandardName)
WHERE x.name_stage IN ['accepted', 'approved']
  AND x.docs_stage IN ['accepted', 'approved']
  AND NOT x.id IN $exclude
  AND coalesce(x.review_mean_score, 0) >= $floor
RETURN x.id AS name, x.description AS description, x.documentation AS documentation,
       x.unit AS unit, coalesce(x.physics_domain, 'unclassified') AS domain,
       x.review_mean_score AS score
ORDER BY x.id
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", action="append", required=True)
    ap.add_argument("--sample", required=True)
    ap.add_argument("--plants", required=True, help="defective plants to extend")
    ap.add_argument("--defective", required=True, help="defective plants file")
    ap.add_argument("--sound", type=int, default=20)
    ap.add_argument("--floor", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=20261216)
    args = ap.parse_args()

    paths = []
    for path in args.cohort:
        paths += [s["path"] for s in json.load(open(path))["sources"]]
    with GraphClient() as client:
        rows = client.query(SAMPLE_QUERY, paths=paths)
        sound = client.query(
            SOUND_QUERY, exclude=sorted({r["name"] for r in rows}), floor=args.floor
        )

    seen, items = set(), []
    for row in sorted(rows, key=lambda r: (r["path"], r["name"])):
        if row["name"] in seen:
            continue
        seen.add(row["name"])
        items.append(
            {
                k: row[k]
                for k in (
                    "name",
                    "description",
                    "documentation",
                    "unit",
                    "domain",
                    "path",
                )
            }
        )

    rng = random.Random(args.seed)
    rng.shuffle(sound)
    planted_sound = [
        {
            "name": row["name"],
            "description": row["description"] or "",
            "documentation": row["documentation"] or "",
            "unit": row["unit"] or "(none)",
            "domain": row["domain"],
            "kind": "planted",
            "label": "sound",
            "class": None,
            "score": row["score"],
        }
        for row in sound[: args.sound]
    ]

    json.dump({"items": items}, open(args.sample, "w"), indent=1)
    defective = json.load(open(args.defective))["items"]
    json.dump(
        {
            "note": "Planted items, defective and sound, read beside the sample and "
            "kept out of its counts.",
            "items": defective + planted_sound,
        },
        open(args.plants, "w"),
        indent=1,
    )
    print(
        f"sample {len(items)} accepted names; planted {len(defective)} defective, "
        f"{len(planted_sound)} sound"
    )


if __name__ == "__main__":
    main()
