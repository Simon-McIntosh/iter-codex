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
            groups[(item.get("cluster_id"), item.get("unit"))].append(path)
        multi = {k: v for k, v in groups.items() if len(v) > 1}
        split = {k: v for k, v in multi.items()
                 if len({table[p]["name"] for p in v}) > 1}
        vibrational = {k: v for k, v in groups.items()
                       if "vibrational" in (items.get(v[0], {}).get("cluster_label") or "").lower()}
        out[form] = {
            "paths": len(table),
            "distinct_names": len({r["name"] for r in table.values()}),
            "flagged": sum(1 for r in table.values() if r.get("rules")),
            "rule_counts": dict(Counter(
                rule for r in table.values() for rule in (r.get("rules") or []))),
            "multi_path_quantities": len(multi),
            "multi_spelling_quantities": len(split),
            "paths_in_multi_spelling": sum(len(v) for v in split.values()),
            "singleton_paths": sum(
                1 for p in table
                if batch_size.get(items.get(p, {}).get("batch_key"), 1) == 1),
            "vibrational_groups": len(vibrational),
            "vibrational_paths": sum(len(v) for v in vibrational.values()),
            "vibrational_spellings": sorted(
                {table[p]["name"] for v in vibrational.values() for p in v}),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="emit JSON")
    args = parser.parse_args()
    result = diagnose(json.loads(RECORD.read_text()))
    if args.json:
        print(json.dumps(result, indent=1, sort_keys=True))
        return
    for form in FORMS:
        block = result[form]
        print(f"{form}: {block['paths']} paths, {block['distinct_names']} names, "
              f"{block['flagged']} flagged {block['rule_counts']}")
        print(f"  multi-path quantities {block['multi_path_quantities']}, "
              f"split across spellings {block['multi_spelling_quantities']} "
              f"({block['paths_in_multi_spelling']} paths)")
        print(f"  singleton-batch paths {block['singleton_paths']}")
        print(f"  vibrational level: {block['vibrational_groups']} groups, "
              f"{block['vibrational_paths']} paths, "
              f"{len(block['vibrational_spellings'])} spellings "
              f"{block['vibrational_spellings']}")
    print(f"{result['singleton_batches']} of {result['batches']} batches hold one path")


if __name__ == "__main__":
    main()