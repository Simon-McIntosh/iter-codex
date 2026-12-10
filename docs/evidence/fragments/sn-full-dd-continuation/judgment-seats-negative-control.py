"""Check the judgment-seat record against its section's negative control.

Green run: the record marks the two measured reader seats as meeting all six
properties, and marks the entry that reads a threshold from a configuration
constant with no fitted measurement as falling short.

Red runs: two mutations of the record in memory, each of which the same
function must reject. A record that marks every entry as meeting the shape
fails, and a record that calls the constant-threshold entry met fails.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

RECORD = Path(__file__).with_name("judgment-seats.json")
READERS = ("whole-rule-reader", "chat-reader")
CONSTANT_THRESHOLD_ENTRY = "duplicate-vocabulary-reuse"


def entry(record: dict, name: str) -> dict:
    return next(e for e in record["entries"] if e["id"] == name)


def verdicts(e: dict) -> dict[str, str]:
    return {k: v["verdict"] for k, v in e["properties"].items()}


def check(record: dict) -> list[str]:
    failures: list[str] = []
    for name in READERS:
        e = entry(record, name)
        not_met = [k for k, v in verdicts(e).items() if v != "met"]
        if not_met:
            failures.append(f"{name} is not marked met on all six: {not_met}")
    e = entry(record, CONSTANT_THRESHOLD_ENTRY)
    if verdicts(e).get("bar_fitted_at_live_rules_on_heldout") != "short":
        failures.append(
            f"{CONSTANT_THRESHOLD_ENTRY} reads as met on the fitted-bar property"
        )
    for e in record["entries"]:
        if any(v == "short" for v in verdicts(e).values()):
            if not any(s["entry"] == e["id"] for s in record["shortfalls"]):
                failures.append(f"{e['id']} is short on a property and unlisted")
    if len(record["shortfalls"]) == len(record["entries"]):
        failures.append(
            "every entry is listed as falling short; the record marks nothing met"
        )
    return failures


def main() -> int:
    base = json.loads(RECORD.read_text())
    failures = check(base)
    print(f"GREEN: {len(failures)} mismatches")
    for f in failures:
        print(f"  {f}")

    everything_met = copy.deepcopy(base)
    for e in everything_met["entries"]:
        for v in e["properties"].values():
            v["verdict"] = "met"
    everything_met["shortfalls"] = []
    red_one = check(everything_met)
    print(f"CONTROL all-entries-met: {len(red_one)} mismatches")
    for f in red_one:
        print(f"  {f}")

    constant_met = copy.deepcopy(base)
    entry(constant_met, CONSTANT_THRESHOLD_ENTRY)["properties"][
        "bar_fitted_at_live_rules_on_heldout"
    ]["verdict"] = "met"
    constant_met["shortfalls"] = [
        s for s in constant_met["shortfalls"] if s["entry"] != CONSTANT_THRESHOLD_ENTRY
    ]
    red_two = check(constant_met)
    print(f"CONTROL constant-threshold-entry-met: {len(red_two)} mismatches")
    for f in red_two:
        print(f"  {f}")

    if failures:
        print("FAILED: the record does not pass its own check")
        return 1
    if not red_one or not red_two:
        print("FAILED: a mutated record passed the check (the check is vacuous)")
        return 1
    print("EXIT=0")
    return 0


if __name__ == "__main__":
    sys.exit(main())
