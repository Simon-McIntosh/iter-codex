#!/usr/bin/env python3
"""Put the revision, tree and command on each arm log's first recorded line.

The gate-log audit reads a log's revision from its first non-blank line that is
not the launch prologue, so a header whose revision sits on line two reads as a
log naming nothing. Every arm log is rewritten in place: the revision line leads,
carrying the tree and the command, and the remaining header fields follow.

usage: fix_headers.py <log> [<log> ...]
"""

from __future__ import annotations

import pathlib
import sys


def rewrite(path: pathlib.Path) -> str:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    fields: dict[str, str] = {}
    body: list[str] = []
    in_header = True
    for line in lines:
        if in_header and line.startswith("# "):
            key, _, value = line[2:].partition(":")
            fields[key.strip()] = value.strip()
            continue
        if in_header and not line.strip():
            continue
        in_header = False
        body.append(line)
    if "revision" not in fields:
        raise SystemExit(f"{path}: no revision header to lead with")
    lead = (
        f"# revision: {fields['revision']} "
        f"tree={fields.get('tree', 'unknown')} "
        f"command={fields.get('command', 'unknown')}"
    )
    header = [lead]
    for key in ("arm", "fence", "host"):
        if key in fields:
            header.append(f"# {key}: {fields[key]}")
    path.write_text("\n".join(header + body) + "\n", encoding="utf-8")
    return fields["revision"]


def main(argv: list[str]) -> int:
    for name in argv:
        print(f"{name} -> {rewrite(pathlib.Path(name))[:12]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
