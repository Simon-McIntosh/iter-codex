"""Check packet coverage and reasons in an independent reading record."""

import argparse
import json
import sys
from pathlib import Path


def load_rows(path: Path) -> list[dict[str, object]]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read JSON input {path}: {error}") from error

    if not isinstance(value, dict) or not isinstance(value.get("rows"), list):
        raise ValueError(f"JSON input {path} must contain a rows array")
    if not all(isinstance(row, dict) for row in value["rows"]):
        raise ValueError(f"JSON input {path} contains a non-object row")
    return value["rows"]


def check_reading(packet_rows: list[dict[str, object]], reading_rows: list[dict[str, object]]) -> list[str]:
    packet_names: dict[int, str] = {}
    errors: list[str] = []

    for row in packet_rows:
        item = row.get("item")
        name = row.get("name")
        if type(item) is not int or not isinstance(name, str):
            errors.append("packet contains a row without an integer item and string name")
            continue
        if item in packet_names:
            errors.append(f"item {item}: duplicate item in packet")
            continue
        packet_names[item] = name

    seen: set[int] = set()
    for row in reading_rows:
        item = row.get("item")
        if type(item) is not int:
            errors.append("item <unknown>: reading row has no integer item")
            continue
        if item not in packet_names:
            errors.append(f"item {item}: not present in packet")
            continue
        if item in seen:
            errors.append(f"item {item}: duplicate reading row")
            continue
        seen.add(item)

        if row.get("name") != packet_names[item]:
            errors.append(f"item {item}: name does not match packet")
        reason = row.get("reason")
        if not isinstance(reason, str) or not reason.strip() or "\n" in reason or "\r" in reason:
            errors.append(f"item {item}: missing one-line reason")

    for item in sorted(packet_names.keys() - seen):
        errors.append(f"item {item}: missing reading row")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet", type=Path)
    parser.add_argument("reading", type=Path)
    arguments = parser.parse_args()

    try:
        errors = check_reading(
            load_rows(arguments.packet),
            load_rows(arguments.reading),
        )
    except ValueError as error:
        print(error, file=sys.stderr)
        return 2

    if errors:
        for error in errors:
            print(error)
        return 1

    print(f"OK: {len(load_rows(arguments.packet))} packet items each have one named reading and a reason.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
