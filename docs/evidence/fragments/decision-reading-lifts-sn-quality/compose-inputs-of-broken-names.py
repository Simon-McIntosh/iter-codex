"""Recount how a draw of composed names went wrong, from its own inputs.

Reads ``compose-inputs-of-broken-names.json``: one row per path and candidate
form, carrying the name composed for it, the rules a per-rule reader attributed
to that name with their probabilities, and the DD fields that fed composition;
plus the batch every path's quantity was composed in (a batch of size one means
the prompt carried no sibling to copy from).

Prints, per form, how many paths a rule flags, the quantities whose paths got
more than one spelling, how many of those paths sat in singleton batches, and
the spellings the molecular vibrational level drew. It reads no model and makes
no network call, so the counts can be reproduced from the committed record.

    python compose-inputs-of-broken-names.py [--json]
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from iter_codex.standard_names.name_consistency import quantity_key

HERE = Path(__file__).resolve().parent
RECORD = HERE / "compose-inputs-of-broken-names.json"
FORMS = ("select", "current")


def diagnose(record: dict) -> dict:
    items = {row["path"]: row for row in record["items"]}
    batch_size = {b["group_key"]: b["n"] for b in record["batches"]}
    tables = {
        form: {r["path"]: r for r in record["attribution"] if r["form"] == form}
        for form in FORMS
    }
    out: dict = {
        "batches": len(record["batches"]),
        "singleton_batches": sum(1 for b in record["batches"] if b["n"] == 1),
    }
    for form, table in tables.items():
        groups: dict = defaultdict(list)
        for path in table:
            item = items.get(path, {})
            groups[quantity_key(path, item.get("unit"))].append(path)
        multi = {k: v for k, v in groups.items() if len(v) > 1}
        split = {
            k: v for k, v in multi.items() if len({table[p]["name"] for p in v}) > 1
        }
        vibrational = {
            k: v for k, v in groups.items() if str(k[0]) == "vibrational_level"
        }
        out[form] = {
            "paths": len(table),
            "distinct_names": len({r["name"] for r in table.values()}),
            "flagged": sum(1 for r in table.values() if r.get("rules")),
            "rule_counts": dict(
                Counter(rule for r in table.values() for rule in (r.get("rules") or []))
            ),
            "multi_path_quantities": len(multi),
            "multi_spelling_quantities": len(split),
            "paths_in_multi_spelling": sum(len(v) for v in split.values()),
            "singleton_paths": sum(
                1
                for p in table
                if batch_size.get(items.get(p, {}).get("batch_key"), 1) == 1
            ),
            "vibrational": {
                str(k[3]): {
                    "paths": len(v),
                    "spellings": sorted({table[p]["name"] for p in v}),
                }
                for k, v in vibrational.items()
            },
        }
    return out


def causes(record: dict) -> dict:
    """Count the composition inputs each break traces to, per form.

    The conditions are the ones a name's own text and its cluster can show:
    whether its quantity was composed to another spelling elsewhere, whether
    the name carries a species or population word, whether its concept is
    shared by more than one cluster, and whether it was composed alone.
    """
    items = {row["path"]: row for row in record["items"]}
    batch_size = {b["group_key"]: b["n"] for b in record["batches"]}
    populations = {
        "density",
        "pressure",
        "temperature",
        "energy",
        "velocity",
        "torque",
        "power",
        "flux",
        "source",
        "ion",
        "electron",
        "neutral",
        "species",
    }
    out = {}
    for form in FORMS:
        table = {r["path"]: r for r in record["attribution"] if r["form"] == form}
        groups: dict = defaultdict(list)
        for path in table:
            item = items.get(path, {})
            groups[quantity_key(path, item.get("unit"))].append(path)
        split = {
            k: v
            for k, v in groups.items()
            if len(v) > 1 and len({table[p]["name"] for p in v}) > 1
        }
        split_paths = {p for paths in split.values() for p in paths}

        def words(row):
            return set(row["name"].lower().replace("_", " ").split())

        population = [p for p, r in table.items() if words(r) & populations]
        shared = [
            p for p, r in table.items() if (items.get(p, {}).get("n_clusters") or 0) > 1
        ]
        alone = [
            p
            for p in table
            if batch_size.get(items.get(p, {}).get("batch_key"), 1) == 1
        ]
        out[form] = {
            "flagged": sum(1 for r in table.values() if r.get("rules")),
            "split_quantities": len(split),
            "split_paths": len(split_paths),
            "flagged_in_split": sum(
                1 for p in table if table[p].get("rules") and p in split_paths
            ),
            "population_paths": len(population),
            "population_flagged": sum(1 for p in population if table[p].get("rules")),
            "shared_cluster_paths": len(shared),
            "shared_cluster_flagged": sum(1 for p in shared if table[p].get("rules")),
            "alone_paths": len(alone),
            "alone_flagged": sum(1 for p in alone if table[p].get("rules")),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="emit JSON")
    parser.add_argument(
        "--write", action="store_true", help="store the recount in the record"
    )
    args = parser.parse_args()
    record = json.loads(RECORD.read_text())
    result = diagnose(record)
    result["causes"] = causes(record)
    if args.write:
        record["diagnosis"] = {
            "batches": result["batches"],
            "singleton_batches": result["singleton_batches"],
            **{form: result[form] for form in FORMS},
            "causes": result["causes"],
        }
        RECORD.write_text(json.dumps(record, indent=1))
        print(f"wrote {RECORD.name}")
    for form in FORMS:
        c = result["causes"][form]
        print(
            f"causes {form}: {c['flagged']} flagged; "
            f"{c['flagged_in_split']} in a split quantity "
            f"({c['split_quantities']} quantities, {c['split_paths']} paths); "
            f"species {c['population_flagged']}/{c['population_paths']}; "
            f"shared clusters {c['shared_cluster_flagged']}/"
            f"{c['shared_cluster_paths']}; "
            f"composed alone {c['alone_flagged']}/{c['alone_paths']}"
        )
    if args.json:
        print(json.dumps(result, indent=1, sort_keys=True))
        return
    for form in FORMS:
        block = result[form]
        print(
            f"{form}: {block['paths']} paths, {block['distinct_names']} names, "
            f"{block['flagged']} flagged {block['rule_counts']}"
        )
        print(
            f"  multi-path quantities {block['multi_path_quantities']}, "
            f"split across spellings {block['multi_spelling_quantities']} "
            f"({block['paths_in_multi_spelling']} paths)"
        )
        print(f"  singleton-batch paths {block['singleton_paths']}")
        for population, group in sorted(block["vibrational"].items()):
            print(
                f"  vibrational level, {population}: {group['paths']} paths, "
                f"{len(group['spellings'])} spellings {group['spellings']}"
            )
    print(f"{result['singleton_batches']} of {result['batches']} batches hold one path")


if __name__ == "__main__":
    main()
