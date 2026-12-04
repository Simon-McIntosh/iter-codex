#!/usr/bin/env python3
"""Check that every held-out packet item has one complete independent reading."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

PACKET_PATH = Path(
    "/home/ITER/mcintos/.cache/imas-codex-name-reading/cascade-heldout/reading-packet.json"
)
DEFAULT_READING_PATH = Path(__file__).with_name("cascade-heldout-reading.json")


def load_json(path: Path, label: str) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read {label}: {exc}") from exc


def check_reading(reading_path: Path) -> int:
    try:
        packet = load_json(PACKET_PATH, "reading packet")
        reading = load_json(reading_path, "reading file")
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    packet_rows = packet.get("rows")
    if not isinstance(packet_rows, list):
        print("ERROR: packet rows are not a list", file=sys.stderr)
        return 1

    packet_names: dict[int, str] = {}
    for row in packet_rows:
        if not isinstance(row, dict) or type(row.get("item")) is not int:
            print(
                "ERROR: packet contains a row without an integer item", file=sys.stderr
            )
            return 1
        item = row["item"]
        if item in packet_names:
            print(f"ERROR: item {item}: duplicate packet item", file=sys.stderr)
            return 1
        name = row.get("name")
        if not isinstance(name, str):
            print(f"ERROR: item {item}: packet name is missing", file=sys.stderr)
            return 1
        packet_names[item] = name

    if not isinstance(reading, dict):
        print("ERROR: reading file root is not an object", file=sys.stderr)
        return 1
    if reading.get("rules_version") != packet.get("rules_version"):
        print("ERROR: rules version does not match packet", file=sys.stderr)
        return 1
    if reading.get("packet_sha256") != packet.get("packet_sha256"):
        print("ERROR: packet digest does not match", file=sys.stderr)
        return 1

    rows = reading.get("rows")
    if not isinstance(rows, list):
        print("ERROR: reading rows are not a list", file=sys.stderr)
        return 1

    seen: set[int] = set()
    totals = {"breaks_a_rule": 0, "conforms": 0}
    for index, row in enumerate(rows, start=1):
        if not isinstance(row, dict) or type(row.get("item")) is not int:
            print(f"ERROR: row {index}: missing integer item", file=sys.stderr)
            return 1
        item = row["item"]
        if item not in packet_names:
            print(f"ERROR: item {item}: not present in packet", file=sys.stderr)
            return 1
        if item in seen:
            print(f"ERROR: item {item}: duplicate reading", file=sys.stderr)
            return 1
        seen.add(item)
        if row.get("name") != packet_names[item]:
            print(f"ERROR: item {item}: name does not match packet", file=sys.stderr)
            return 1

        verdict = row.get("reading")
        if not isinstance(verdict, str) or verdict not in totals:
            print(f"ERROR: item {item}: invalid reading", file=sys.stderr)
            return 1
        totals[verdict] += 1

        reason = row.get("reason")
        if (
            not isinstance(reason, str)
            or not reason.strip()
            or "\n" in reason
            or "\r" in reason
        ):
            print(f"ERROR: item {item}: missing one-line reason", file=sys.stderr)
            return 1

        broken_rule = row.get("rule_broken")
        if verdict == "breaks_a_rule" and (
            not isinstance(broken_rule, str) or not broken_rule.strip()
        ):
            print(f"ERROR: item {item}: broken rule is missing", file=sys.stderr)
            return 1
        if verdict == "conforms" and broken_rule is not None:
            print(
                f"ERROR: item {item}: conforming row must have a null rule",
                file=sys.stderr,
            )
            return 1

    for item in sorted(packet_names):
        if item not in seen:
            print(f"ERROR: item {item}: packet item has no reading", file=sys.stderr)
            return 1

    if reading.get("counts") != totals:
        print("ERROR: stated counts do not match the reading rows", file=sys.stderr)
        return 1

    print(
        f"PASS: {len(seen)} rows; {totals['breaks_a_rule']} breaks, "
        f"{totals['conforms']} conforms"
    )
    return 0


def main() -> int:
    reading_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_READING_PATH
    if len(sys.argv) > 2:
        print("usage: cascade-heldout-reading-check.py [reading.json]", file=sys.stderr)
        return 2
    return check_reading(reading_path)


if __name__ == "__main__":
    raise SystemExit(main())
