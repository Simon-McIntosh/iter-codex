"""Check a fresh reading through the repository's shared completeness checker."""

import argparse
import importlib.util
import json
import sys
import tempfile
from pathlib import Path
from typing import Any


def load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read JSON input {path}: {error}") from error


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet", type=Path)
    parser.add_argument("reading", type=Path)
    arguments = parser.parse_args()

    try:
        packet = load_json(arguments.packet)
        reading = load_json(arguments.reading)
    except ValueError as error:
        print(error, file=sys.stderr)
        return 2

    if not isinstance(packet, dict) or not isinstance(packet.get("rows"), list):
        print("packet: expected an object with a rows array", file=sys.stderr)
        return 2
    if not isinstance(reading, dict) or not isinstance(reading.get("rows"), list):
        print("reading: expected an object with a rows array", file=sys.stderr)
        return 2

    owner_path = (
        Path(__file__).resolve().parent.parent
        / "final-holdout"
        / "second-reading-check.py"
    )
    spec = importlib.util.spec_from_file_location("shared_reading_checker", owner_path)
    if spec is None or spec.loader is None:
        print(f"cannot load shared checker: {owner_path}", file=sys.stderr)
        return 2
    owner = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(owner)
    except (OSError, ImportError) as error:
        print(f"cannot load shared checker: {error}", file=sys.stderr)
        return 2

    with tempfile.TemporaryDirectory(prefix="fresh-reading-check-") as temporary:
        scratch = Path(temporary)
        (scratch / "reading-packet-second-reader.json").write_text(
            json.dumps(packet["rows"], ensure_ascii=False), encoding="utf-8"
        )
        adapted_reading = {
            "items": reading["rows"],
            "packet_items": reading.get("packet_items", len(packet["rows"])),
            "items_read": reading.get("items_read", len(reading["rows"])),
            "counts": reading.get("counts"),
        }
        adapted_path = scratch / "second-reading.json"
        adapted_path.write_text(
            json.dumps(adapted_reading, ensure_ascii=False), encoding="utf-8"
        )

        original_file = owner.__file__
        original_argv = sys.argv
        try:
            owner.__file__ = str(scratch / "second-reading-check.py")
            sys.argv = [str(owner.__file__), "--reading-file", str(adapted_path)]
            return owner.main()
        finally:
            owner.__file__ = original_file
            sys.argv = original_argv


if __name__ == "__main__":
    raise SystemExit(main())
