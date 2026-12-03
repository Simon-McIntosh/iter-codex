"""Check that each packet entry has one complete second-reader row."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


def load_json(path: Path, label: str) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"{label}: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reading-file",
        type=Path,
        help="reading JSON to check (defaults to the delivered reading)",
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    packet_path = root / "reading-packet-second-reader.json"
    reading_path = args.reading_file or root / "second-reading.json"
    packet = load_json(packet_path, "packet")
    reading = load_json(reading_path, "reading")
    issues: list[str] = []

    if not isinstance(packet, list):
        print("packet: expected an array of items", file=sys.stderr)
        return 1
    if not isinstance(reading, dict):
        print("reading: expected a JSON object", file=sys.stderr)
        return 1

    packet_by_number: dict[int, dict[str, Any]] = {}
    packet_order: list[int] = []
    for index, item in enumerate(packet, start=1):
        if not isinstance(item, dict):
            issues.append(f"packet row {index}: expected an object")
            continue
        number = item.get("item")
        name = item.get("name")
        if not isinstance(number, int) or isinstance(number, bool):
            issues.append(f"packet row {index}: missing integer item number")
            continue
        if not isinstance(name, str) or not name:
            issues.append(f"item {number}: packet name is missing")
            continue
        if number in packet_by_number:
            issues.append(f"item {number}: duplicate packet item")
            continue
        packet_by_number[number] = item
        packet_order.append(number)

    rows = reading.get("items")
    if not isinstance(rows, list):
        print("reading: items must be an array", file=sys.stderr)
        return 1

    rows_by_number: dict[int, list[dict[str, Any]]] = {}
    for index, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            issues.append(f"reading row {index}: expected an object")
            continue
        number = row.get("item")
        if not isinstance(number, int) or isinstance(number, bool):
            issues.append(f"reading row {index}: missing integer item number")
            continue
        if number not in packet_by_number:
            issues.append(f"item {number}: no matching packet item")
            continue
        rows_by_number.setdefault(number, []).append(row)

    totals = {"breaks_a_rule": 0, "conforms": 0}
    for number in packet_order:
        matches = rows_by_number.get(number, [])
        if not matches:
            issues.append(f"item {number}: missing reading row")
            continue
        if len(matches) > 1:
            issues.append(f"item {number}: duplicate reading rows")
        row = matches[0]
        expected_name = packet_by_number[number]["name"]
        if row.get("name") != expected_name:
            issues.append(f"item {number}: name does not match packet")

        verdict = row.get("reading")
        if verdict not in totals:
            issues.append(f"item {number}: invalid reading")
        else:
            totals[verdict] += 1

        rule = row.get("rule_broken")
        if verdict == "breaks_a_rule" and (
            not isinstance(rule, str) or not rule.strip()
        ):
            issues.append(f"item {number}: missing broken rule")
        if verdict == "conforms" and rule is not None:
            issues.append(f"item {number}: conforming row has a broken rule")

        reason = row.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            issues.append(f"item {number}: missing reason")
        elif "\n" in reason or "\r" in reason:
            issues.append(f"item {number}: reason must be one line")

    if reading.get("packet_items") != len(packet):
        issues.append(f"packet: recorded packet_items does not equal {len(packet)}")
    if reading.get("items_read") != len(packet):
        issues.append(f"reading: items_read does not equal {len(packet)}")

    recorded_counts = reading.get("counts")
    if not isinstance(recorded_counts, dict):
        issues.append("reading: missing counts object")
    else:
        for verdict, total in totals.items():
            if recorded_counts.get(verdict) != total:
                issues.append(f"reading: {verdict} count does not equal {total}")

    if issues:
        for issue in issues:
            print(issue, file=sys.stderr)
        return 1

    print(
        f"OK: {len(packet)} items; {totals['breaks_a_rule']} breaks_a_rule; "
        f"{totals['conforms']} conforms"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
