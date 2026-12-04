#!/usr/bin/env python3
"""Bind the packet snapshot and delegate reading validation to its shared checker."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

DEFAULT_READING_PATH = Path(__file__).with_name("cascade-heldout-reading.json")
OWNER_CHECKER_PATH = (
    Path(__file__).resolve().parent / "final-holdout" / "second-reading-check.py"
)


def load_json(path: Path, label: str) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read {label}: {exc}") from exc


def packet_from_snapshot(reading: dict[str, Any]) -> dict[str, Any]:
    if reading.get("packet_snapshot_encoding") != "gzip+hex":
        raise ValueError("unsupported packet snapshot encoding")
    encoded = reading.get("packet_snapshot_gzip_hex")
    if not isinstance(encoded, str):
        raise ValueError("packet snapshot is missing")
    try:
        compressed = bytes.fromhex(encoded)
        packet_bytes = gzip.decompress(compressed)
    except (ValueError, OSError) as exc:
        raise ValueError(f"cannot decode packet snapshot: {exc}") from exc

    actual_digest = hashlib.sha256(packet_bytes).hexdigest()
    if reading.get("packet_sha256") != actual_digest:
        raise ValueError(
            f"packet snapshot digest mismatch: expected {reading.get('packet_sha256')}, "
            f"found {actual_digest}"
        )
    try:
        packet = json.loads(packet_bytes)
    except json.JSONDecodeError as exc:
        raise ValueError(f"packet snapshot is not valid JSON: {exc}") from exc
    if not isinstance(packet, dict):
        raise ValueError("packet snapshot root is not an object")
    if reading.get("rules_version") != packet.get("rules_version"):
        raise ValueError("rules version does not match packet snapshot")
    if not isinstance(packet.get("rows"), list):
        raise ValueError("packet snapshot rows are not a list")
    return packet


def run_owner_check(packet: dict[str, Any], reading: dict[str, Any]) -> int:
    if not OWNER_CHECKER_PATH.is_file():
        print(
            f"ERROR: shared checker is missing: {OWNER_CHECKER_PATH}", file=sys.stderr
        )
        return 1
    temporary_root = os.environ.get("TMPDIR")
    if not temporary_root or not Path(temporary_root).is_dir():
        print("ERROR: TMPDIR is not an available directory", file=sys.stderr)
        return 1

    packet_rows = packet["rows"]
    reading_rows = reading.get("rows")
    if not isinstance(reading_rows, list):
        print("ERROR: reading rows are not a list", file=sys.stderr)
        return 1

    temporary_path = ""
    try:
        with tempfile.TemporaryDirectory(
            prefix="cascade-reading-check-", dir=temporary_root
        ) as directory:
            temporary_path = str(Path(directory).resolve())
            root = Path(temporary_path)
            packet_view = [
                {"item": row.get("item"), "name": row.get("name")}
                if isinstance(row, dict)
                else row
                for row in packet_rows
            ]
            owner_reading = {
                "packet_items": len(packet_rows),
                "items_read": len(reading_rows),
                "counts": reading.get("counts"),
                "items": reading_rows,
            }
            (root / "reading-packet-second-reader.json").write_text(
                json.dumps(packet_view), encoding="utf-8"
            )
            (root / "second-reading.json").write_text(
                json.dumps(owner_reading), encoding="utf-8"
            )
            owner_copy = root / "second-reading-check.py"
            shutil.copyfile(OWNER_CHECKER_PATH, owner_copy)
            completed = subprocess.run(
                [sys.executable, str(owner_copy)],
                cwd=root,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            if completed.stdout:
                sys.stdout.write(completed.stdout)
            if completed.stderr:
                sys.stderr.write(completed.stderr)
            print(f"shared checker EXIT={completed.returncode}")
            print(
                f"temporary workspace before cleanup: {sorted(p.name for p in root.iterdir())}"
            )
            listing = subprocess.run(
                ["ls", "-la", str(root)],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if listing.stdout:
                sys.stdout.write(listing.stdout)
            if listing.stderr:
                sys.stderr.write(listing.stderr)
            disk_use = subprocess.run(
                ["du", "-sh", str(root)],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if disk_use.stdout:
                sys.stdout.write(disk_use.stdout)
            if disk_use.stderr:
                sys.stderr.write(disk_use.stderr)
            return completed.returncode
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"ERROR: shared checker could not run: {exc}", file=sys.stderr)
        return 1
    finally:
        if temporary_path:
            print(f"temporary workspace removed: {temporary_path}")


def check_reading(reading_path: Path) -> int:
    try:
        reading = load_json(reading_path, "reading file")
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    if not isinstance(reading, dict):
        print("ERROR: reading file root is not an object", file=sys.stderr)
        return 1
    try:
        packet = packet_from_snapshot(reading)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return run_owner_check(packet, reading)


def main() -> int:
    reading_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_READING_PATH
    if len(sys.argv) > 2:
        print("usage: cascade-heldout-reading-check.py [reading.json]", file=sys.stderr)
        return 2
    return check_reading(reading_path)


if __name__ == "__main__":
    raise SystemExit(main())
