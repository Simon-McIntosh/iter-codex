"""Census removed DD paths and stage a current-dictionary lifecycle repair."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree as ET

import imas_data_dictionaries as idd

from iter_codex import dd_version
from iter_codex.graph.client import GraphClient

REPAIR = """
UNWIND $paths AS p
MATCH (n:IMASNode {id: p.id})
WHERE n.lifecycle_status = 'removed'
SET n.lifecycle_status = p.lifecycle_status, n.renamed_to = null
RETURN count(n) AS changed
"""
DRY_RUN = """
UNWIND $paths AS p
MATCH (n:IMASNode {id: p.id})
WHERE n.lifecycle_status = 'removed'
RETURN count(n) AS would_change
"""


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--records", type=Path, required=True)
    args = parser.parse_args()
    xml = idd.get_dd_xml(dd_version)
    root = ET.fromstring(xml)
    current = {}

    def walk(el, path, inherited):
        status = el.get("lifecycle_status") or inherited
        current[path] = status
        for field in el.findall("field"):
            walk(field, f"{path}/{field.get('name')}", status)

    for ids in root.iter("IDS"):
        walk(ids, ids.get("name"), ids.get("lifecycle_status"))
    independent = {
        f"{ids.get('name')}/{field.get('path')}"
        for ids in root.iter("IDS")
        for field in ids.iter("field")
    } | {ids.get("name") for ids in root.iter("IDS")}
    assert set(current) == independent, (
        "Name traversal disagrees with XML path attributes"
    )
    assert current["core_profiles/profiles_1d/electrons/temperature"] != "removed"
    with GraphClient() as gc:
        positive = gc.query(
            "MATCH (n:IMASNode {id: $id}) RETURN n.id AS id, n.lifecycle_status AS status",
            id="core_profiles/profiles_1d/electrons/temperature",
        )
        assert len(positive) == 1 and positive[0]["status"] != "removed"
        versions = gc.query("MATCH (d:DDVersion) RETURN d.id AS id ORDER BY id")
        rows = gc.query(
            "MATCH (n:IMASNode {lifecycle_status: 'removed'}) RETURN n.id AS id ORDER BY id"
        )
        assert rows, "Removed cohort unexpectedly empty"
        records = [
            {
                "id": r["id"],
                "present": r["id"] in current,
                "lifecycle_status": current.get(r["id"]),
            }
            for r in rows
        ]
        present = [r for r in records if r["present"]]
        absent = [r for r in records if not r["present"]]
        paths = [
            {"id": r["id"], "lifecycle_status": r["lifecycle_status"]} for r in present
        ]
        assert all(
            p["lifecycle_status"] and p["lifecycle_status"] != "removed" for p in paths
        )
        dry = gc.query(DRY_RUN, paths=paths)[0]["would_change"]
        gc.query("EXPLAIN " + REPAIR, paths=paths)
        negative = absent[0]["id"] if absent else None
        control = (
            gc.query(
                "MATCH (n:IMASNode {id: $id}) RETURN n.lifecycle_status AS status",
                id=negative,
            )
            if negative
            else []
        )
        assert not absent or control == [{"status": "removed"}]
    args.records.write_text(json.dumps(records, indent=2) + "\n")
    by_ids = {}
    for r in records:
        counts = by_ids.setdefault(r["id"].split("/")[0], Counter(present=0, absent=0))
        counts["present" if r["present"] else "absent"] += 1
    report = {
        "dd_version": dd_version,
        "xml_sha256": hashlib.sha256(xml).hexdigest(),
        "graph_versions": versions,
        "removed_total": len(rows),
        "present": len(present),
        "absent": len(absent),
        "by_ids": {k: dict(v) for k, v in sorted(by_ids.items())},
        "samples_present": present[:20],
        "samples_absent": absent[:20],
        "dry_run_would_change": dry,
        "repair_applied": False,
        "negative_control": {"id": negative, "status_after_dry_run": control},
        "full_records": str(args.records),
        "repair_statement": REPAIR,
    }
    examples = [
        "langmuir_probes/probe/position_static/r",
        "mhd/ggd/j_tor/values",
        "equilibrium/time_slice/boundary_separatrix/closest_wall_point/z",
    ]
    report["positive_control"] = positive
    report["independent_xml_path_count"] = len(independent)
    report["brief_examples"] = {
        version: {
            path: path
            in {
                f"{ids.get('name')}/{field.get('path')}"
                for ids in ET.fromstring(idd.get_dd_xml(version)).iter("IDS")
                for field in ids.iter("field")
            }
            for path in examples
        }
        for version in ("4.1.0", dd_version)
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                k: report[k]
                for k in (
                    "dd_version",
                    "removed_total",
                    "present",
                    "absent",
                    "dry_run_would_change",
                    "negative_control",
                )
            }
        )
    )


if __name__ == "__main__":
    main()
