"""Census of the DD build's path physics domains, read from the live graph.

Read-only. Every count in ``dd-path-domain-review.json`` comes from this one run.

The mechanism that set a path's domain is the ``domain_source`` property the
classifier writes. This script reads the values the classifier writes from its
own source rather than holding a list, and fails if the graph carries a
mechanism the source does not write.

Usage:
    python dd-path-domain-review-run.py [--out PATH] [--seed N]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from iter_codex.definitions.physics import load_isn_physics_domains
from iter_codex.graph.client import GraphClient
from iter_codex.standard_names.domain_decision import (
    candidate_domains,
    ids_domain_map,
)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
CLASSIFIER = ROOT / "iter_codex/graph/dd_domain_classifier.py"
RESULTS = HERE / "dd-path-domain-review.json"
SEED = 20261123
SAMPLE_PER_DOMAIN = 5


def _classifier_mechanisms() -> tuple[set[str], set[str]]:
    """The ``domain_source`` values the classifier writes, and its non-assigning ones."""
    source = CLASSIFIER.read_text(encoding="utf-8")
    write_values = {
        m.group(1)
        for m in re.finditer(
            r"domain_source[\"']?\s*[:=]\s*[\"']([a-z_]+)[\"']", source
        )
    }
    if not write_values:
        raise RuntimeError("classifier writes no domain_source literal")
    non_assigning = {
        m.group(1)
        for m in re.finditer(
            r"physics_domain\s*=\s*null[\s\S]{0,240}?"
            r"domain_source\s*=\s*[\"']([a-z_]+)[\"']",
            source,
        )
    }
    return write_values, non_assigning


def _one(gc: GraphClient, cypher: str, **params) -> dict:
    rows = gc.query(cypher, **params)
    if len(rows) != 1:
        raise RuntimeError(f"expected one row, got {len(rows)}")
    return rows[0]


def _property_checks(gc: GraphClient) -> list[dict]:
    """Fail closed when a queried property is absent: candidates>0, with_prop=0."""
    checks = []
    for label, prop in (
        ("IMASNode", "physics_domain"),
        ("IMASNode", "domain_source"),
        ("IMASNode", "ids"),
        ("IMASNode", "documentation"),
        ("StandardName", "physics_domain"),
    ):
        row = _one(
            gc,
            f"MATCH (n:{label}) RETURN count(n) AS candidates, "
            f"count(n.{prop}) AS with_prop",
        )
        if row["candidates"] == 0:
            raise RuntimeError(f"{label} is empty; cannot census")
        if row["with_prop"] == 0:
            raise RuntimeError(
                f"{label}.{prop} is absent (zero of {row['candidates']}); "
                "the property name is wrong"
            )
        checks.append(
            {
                "label": label,
                "property": prop,
                "candidates": row["candidates"],
                "with_prop": row["with_prop"],
            }
        )
    for rel in ("FROM_DD_PATH", "PRODUCED_NAME"):
        row = _one(gc, f"MATCH ()-[r:{rel}]->() RETURN count(r) AS c")
        if row["c"] == 0:
            raise RuntimeError(f"relationship {rel} is absent")
        checks.append({"relationship": rel, "count": row["c"]})
    return checks


def _positive_control(gc: GraphClient, path_rows: list[dict]) -> dict:
    """A removed value known present before the rerun must be counted twice alike."""
    first = sum(1 for row in path_rows if row["d"] == "core_plasma_physics")
    second = _one(
        gc,
        "MATCH (n:IMASNode) WHERE n.physics_domain = 'core_plasma_physics' "
        "RETURN count(n) AS c",
    )["c"]
    if first == 0 or second == 0:
        raise RuntimeError(
            "positive control is zero: core_plasma_physics paths not found, "
            "the census reads no data"
        )
    if first != second:
        raise RuntimeError(
            f"positive control disagrees: bucket scan {first}, independent statement {second}"
        )
    return {
        "value": "core_plasma_physics",
        "count_from_census": first,
        "count_from_independent_statement": second,
        "agrees": True,
    }


def _samples(gc: GraphClient, path_rows: list[dict], seed: int) -> list[dict]:
    by_domain: dict[str, list[str]] = defaultdict(list)
    for row in path_rows:
        by_domain[row["d"]].append(row["id"])
    chosen: list[tuple[str, str]] = []
    for domain in sorted(by_domain):
        ids = sorted(by_domain[domain])
        picked = random.Random(f"{seed}:{domain}").sample(
            ids, min(SAMPLE_PER_DOMAIN, len(ids))
        )
        chosen.extend((domain, path) for path in picked)
    docs = {
        row["id"]: row["documentation"]
        for row in gc.query(
            "UNWIND $ids AS id MATCH (n:IMASNode {id: id}) "
            "RETURN n.id AS id, n.documentation AS documentation",
            ids=[path for _, path in chosen],
        )
    }
    if len(docs) != len(chosen):
        raise RuntimeError(
            f"documentation missing for sampled paths: {len(docs)} of {len(chosen)}"
        )
    grouped: dict[str, list[dict]] = defaultdict(list)
    for domain, path in chosen:
        grouped[domain].append({"path": path, "documentation": docs[path]})
    return [{"domain": d, "paths": grouped[d]} for d in sorted(grouped)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=RESULTS)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    ruled = set(load_isn_physics_domains())
    code_mechanisms, non_assigning = _classifier_mechanisms()
    if not non_assigning:
        raise RuntimeError("classifier writes no non-assigning mechanism")

    with GraphClient() as gc:
        checks = _property_checks(gc)

        mech_rows = gc.query(
            "MATCH (n:IMASNode) WHERE n.physics_domain IS NOT NULL "
            "RETURN n.domain_source AS mechanism, count(*) AS paths "
            "ORDER BY paths DESC"
        )
        null_rows = gc.query(
            "MATCH (n:IMASNode) WHERE n.physics_domain IS NULL "
            "RETURN n.domain_source AS reason, count(*) AS paths "
            "ORDER BY paths DESC"
        )
        path_rows = gc.query(
            "MATCH (n:IMASNode) WHERE n.physics_domain IS NOT NULL "
            "RETURN n.id AS id, n.physics_domain AS d ORDER BY n.id"
        )
        if not path_rows:
            raise RuntimeError("no path carries a domain; census reads nothing")
        total_with_domain = _one(
            gc,
            "MATCH (n:IMASNode) WHERE n.physics_domain IS NOT NULL "
            "RETURN count(n) AS c",
        )["c"]
        if len(path_rows) != total_with_domain:
            raise RuntimeError(
                f"path list {len(path_rows)} disagrees with count {total_with_domain}"
            )

        positive = _positive_control(gc, path_rows)

        says_none = [
            {
                "path": row["id"],
                "domain": row["d"],
                "documentation": row["documentation"],
            }
            for row in gc.query(
                "MATCH (n:IMASNode) "
                "WHERE n.physics_domain IS NOT NULL "
                "AND n.domain_source IN $non_assigning "
                "RETURN n.id AS id, n.physics_domain AS d, "
                "n.documentation AS documentation ORDER BY n.id",
                non_assigning=sorted(non_assigning),
            )
        ]

        removed_rows = gc.query(
            "MATCH (n:IMASNode) WHERE n.physics_domain IS NOT NULL "
            "AND NOT (n.physics_domain IN $ruled) "
            "RETURN n.id AS id, n.physics_domain AS d ORDER BY n.id",
            ruled=sorted(ruled),
        )
        if not removed_rows:
            raise RuntimeError(
                "no removed value found; the positive control says one is present"
            )

        name_rows = gc.query(
            "MATCH (sn:StandardName) WHERE sn.physics_domain IS NOT NULL "
            "OPTIONAL MATCH (sn)<-[:PRODUCED_NAME]-(src:StandardNameSource)"
            "-[:FROM_DD_PATH]->(p:IMASNode) "
            "RETURN sn.id AS name, sn.physics_domain AS domain, "
            "collect(DISTINCT p.id) AS paths"
        )

        agree_totals = gc.query(
            "MATCH (p:IMASNode)<-[:FROM_DD_PATH]-(src:StandardNameSource)"
            "-[:PRODUCED_NAME]->(sn:StandardName) "
            "WHERE p.physics_domain IS NOT NULL AND sn.physics_domain IS NOT NULL "
            "RETURN p.physics_domain AS domain, count(DISTINCT p.id) AS paths, "
            "count(DISTINCT sn.id) AS names"
        )
        agree_pairs = gc.query(
            "MATCH (p:IMASNode)<-[:FROM_DD_PATH]-(src:StandardNameSource)"
            "-[:PRODUCED_NAME]->(sn:StandardName) "
            "WHERE p.physics_domain IS NOT NULL AND sn.physics_domain IS NOT NULL "
            "WITH DISTINCT p.id AS pid, sn.id AS sid, "
            "p.physics_domain AS domain, sn.physics_domain AS name_domain "
            "RETURN domain, name_domain, count(*) AS pairs"
        )

        samples = _samples(gc, path_rows, args.seed)

    mechanisms = {row["mechanism"] for row in mech_rows}
    unknown = {m for m in mechanisms if m is not None} - code_mechanisms
    if unknown:
        raise RuntimeError(
            f"graph carries mechanisms the classifier does not write: {sorted(unknown)}"
        )
    if says_none and not non_assigning:
        raise RuntimeError("paths carry a domain under a non-assigning mechanism")
    buckets = []
    for row in mech_rows:
        mechanism = row["mechanism"]
        kind = (
            "no recorded mechanism"
            if mechanism is None
            else "recorded mechanism says none"
            if mechanism in non_assigning
            else "assigning mechanism"
        )
        buckets.append({"mechanism": mechanism, "paths": row["paths"], "kind": kind})
    bucket_sum = sum(b["paths"] for b in buckets)
    if bucket_sum != len(path_rows):
        raise RuntimeError(
            f"mechanism buckets sum {bucket_sum} disagrees with paths {len(path_rows)}"
        )

    removed_counts = Counter(row["d"] for row in removed_rows)
    removed_values = [
        {"value": value, "paths": count}
        for value, count in sorted(removed_counts.items())
    ]

    ids_map = ids_domain_map()
    match = no_match = 0
    unmatched: list[dict] = []
    for row in name_rows:
        sources = {path: None for path in row["paths"] if path is not None}
        candidates = set(candidate_domains(sources, ids_map))
        if row["domain"] in candidates:
            match += 1
        else:
            no_match += 1
            if len(unmatched) < 25:
                unmatched.append(
                    {
                        "name": row["name"],
                        "domain": row["domain"],
                        "candidates": sorted(candidates),
                    }
                )

    totals = {row["domain"]: row for row in agree_totals}
    pair_counts: dict[str, Counter] = defaultdict(Counter)
    for row in agree_pairs:
        pair_counts[row["domain"]][row["name_domain"]] += row["pairs"]
    agreement = []
    for domain in sorted(pair_counts):
        pairs = sum(pair_counts[domain].values())
        agreeing = pair_counts[domain].get(domain, 0)
        agreement.append(
            {
                "domain": domain,
                "paths": totals.get(domain, {}).get("paths", 0),
                "names": totals.get(domain, {}).get("names", 0),
                "path_name_pairs": pairs,
                "agreeing_pairs": agreeing,
                "agreement_rate": round(agreeing / pairs, 4) if pairs else None,
                "name_domains": dict(pair_counts[domain].most_common()),
            }
        )
    pairs_total = sum(a["path_name_pairs"] for a in agreement)
    pairs_agreeing = sum(a["agreeing_pairs"] for a in agreement)

    payload = {
        "generated_by": Path(__file__).name,
        "seed": args.seed,
        "sample_per_domain": SAMPLE_PER_DOMAIN,
        "ruled_vocabulary": sorted(ruled),
        "ruled_vocabulary_size": len(ruled),
        "classifier_mechanisms_from_source": sorted(code_mechanisms),
        "non_assigning_mechanisms": sorted(non_assigning),
        "property_checks": checks,
        "positive_control": positive,
        "paths_with_domain": len(path_rows),
        "mechanism_buckets": buckets,
        "mechanism_bucket_sum": bucket_sum,
        "mechanism_says_none": {"count": len(says_none), "paths": says_none},
        "paths_without_domain": {
            "total": sum(row["paths"] for row in null_rows),
            "by_reason": [
                {"reason": row["reason"], "paths": row["paths"]} for row in null_rows
            ],
        },
        "removed_values": {
            "total_paths": len(removed_rows),
            "values": removed_values,
            "paths": [{"path": row["id"], "domain": row["d"]} for row in removed_rows],
        },
        "name_candidates": {
            "method": "candidate_domains({path: None for path in sources}, ids_domain_map())",
            "names_compared": len(name_rows),
            "domain_is_a_candidate": match,
            "domain_is_a_candidate_rate": round(match / len(name_rows), 4)
            if name_rows
            else None,
            "domain_matches_no_candidate": no_match,
            "unmatched_sample": unmatched,
        },
        "domain_agreement": agreement,
        "agreement_totals": {
            "path_name_pairs": pairs_total,
            "agreeing_pairs": pairs_agreeing,
            "rate": round(pairs_agreeing / pairs_total, 4) if pairs_total else None,
        },
        "samples": samples,
    }
    text = json.dumps(payload, sort_keys=True, indent=2) + "\n"
    args.out.write_text(text)
    print(
        "SUMMARY "
        + json.dumps(
            {
                "paths_with_domain": payload["paths_with_domain"],
                "buckets": [[b["mechanism"], b["paths"]] for b in buckets],
                "says_none": len(says_none),
                "without_domain": payload["paths_without_domain"]["total"],
                "removed": len(removed_rows),
                "name_match": match,
                "name_no_match": no_match,
                "agreement_rate": payload["agreement_totals"]["rate"],
            },
            sort_keys=True,
        ),
        flush=True,
    )
    print(f"RESULT_SHA256={hashlib.sha256(text.encode()).hexdigest()}", flush=True)


if __name__ == "__main__":
    main()
