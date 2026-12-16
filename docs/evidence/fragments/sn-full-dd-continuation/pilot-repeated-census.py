"""Assign the census classes the repeated pilot's cohort is drawn from.

The cohort rule and the class taxonomy already have owners: the drawing rule is
``pilot-cohort.py`` and the classifier is ``full-dd-census-run.py``. This script
adds neither. It reads the live graph through the classifier's own
``read_population`` and ``classify_all``, joins each path to the binding the
classifier picked, and writes the rows the drawing rule consumes to the run
directory, because 44k rows do not belong in a committed evidence file.

Every statement goes through ``Session.execute_read``, so the server refuses a
write; this script makes no model call and writes nothing to the graph.

    pilot-repeated-census.py --out <rows.json>

The output carries the class counts, the graph-reported path total, the
classifier's partition assertion and one row per path:
``{path, ids, domain, class, detail{name_id, name_stage, docs_stage}}``.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from collections import Counter, defaultdict
from pathlib import Path

CENSUS = Path(__file__).with_name("full-dd-census-run.py")


def load_owner(path: Path):
    """Import a sibling evidence script as a module, without copying it."""
    spec = importlib.util.spec_from_file_location(
        "_owner_" + path.stem.replace("-", "_"), path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    census = load_owner(CENSUS)
    from iter_codex import dd_version as configured_dd_version
    from iter_codex.graph.client import GraphClient

    log = census.QueryLog()
    with GraphClient() as client:
        with client.session() as session:
            population = census.read_population(session, log, configured_dd_version)
            current = log.read(
                session,
                "population/current_dd_version",
                "MATCH (d:DDVersion) WHERE d.is_current = true RETURN d.id AS id",
            )

    population["dd_version"] = configured_dd_version
    population["graph_current_dd_version"] = current[0]["id"] if current else None
    result = census.classify_all(population)
    partition = census.assert_partition(result["counts"], population["reported_total"])

    bindings_by = defaultdict(list)
    for binding in population["bindings"]:
        bindings_by[binding["path"]].append(binding)

    rows = []
    for node in population["nodes"]:
        binding = census.pick_binding(bindings_by.get(node["path"], []))
        detail = {}
        if binding is not None:
            detail = {
                "name_id": binding["name_id"],
                "name_stage": binding["name_stage"],
                "docs_stage": binding["docs_stage"],
            }
        rows.append(
            {
                "path": node["path"],
                "ids": node["ids_name"],
                "domain": node["domain"],
                "class": result["assigned"][node["path"]],
                "detail": detail,
            }
        )

    record = {
        "dd_version": configured_dd_version,
        "graph_current_dd_version": population["graph_current_dd_version"],
        "population": {
            "reported_total": population["reported_total"],
            "rows": len(rows),
        },
        "partition": partition,
        "class_counts": dict(sorted(Counter(result["assigned"].values()).items())),
        "rows": rows,
    }
    text = json.dumps(record, indent=1) + "\n"
    Path(args.out).write_text(text)
    record["sha256"] = hashlib.sha256(text.encode()).hexdigest()
    print(
        json.dumps(
            {
                "out": args.out,
                "rows": len(rows),
                "reported_total": population["reported_total"],
                "partition_match": partition["match"],
                "sha256": record["sha256"],
                "class_counts": record["class_counts"],
            },
            indent=1,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
