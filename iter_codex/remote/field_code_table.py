"""Build a facility's field-code table from its catalogue and store it privately.

Invoke with ``uv run python -m iter_codex.remote.field_code_table --help``. The
table's rows name real archive codes and the meanings read for them, so the
receipt and the table it writes are private: write both under the private cache,
never into the repository.

The meanings are read from the graph's own ``ArchiveFieldCode`` nodes, so the
graph is the store of a code's reading and the row it came from; the roles are
read from the sources the table records. A build is deterministic, so a second
build changes no entry, and that is asserted rather than assumed.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from iter_codex.discovery.signals.field_code_definitions import (
    definitions_by_code,
    read_private_definitions,
)
from iter_codex.discovery.signals.field_codes_graph import build_from_graph
from iter_codex.graph.client import GraphClient


def build(
    *,
    facility: str,
    definitions: Path,
    receipt_path: Path,
    dry_run: bool = False,
) -> dict:
    """Build the table twice, prove it is stable, and write the private output."""
    started = datetime.now(UTC)
    receipt: dict = {
        "facility": facility,
        "taken_at": started.isoformat(),
        "archive_contacted": False,
        "document_host_contacted": False,
    }
    read = read_private_definitions(definitions)
    grouped = definitions_by_code(read)
    receipt["definitions"] = len(read)
    receipt["definition_codes"] = len(grouped)
    with GraphClient() as graph:
        first = build_from_graph(graph, facility, defined_codes=set(grouped))
        table = first["table"]
        second = build_from_graph(graph, facility, defined_codes=set(grouped))
        first_rows = [entry.as_dict() for entry in table.entries]
        second_rows = [entry.as_dict() for entry in second["table"].entries]
        receipt["repeat"] = {
            "entries_changed": sum(
                1 for a, b in zip(first_rows, second_rows, strict=False) if a != b
            )
            + abs(len(first_rows) - len(second_rows))
        }
        if receipt["repeat"]["entries_changed"]:
            raise RuntimeError("A repeated build changed an entry")
        receipt["summary"] = first["summary"]
        receipt["entries"] = first_rows
        receipt["conflicts"] = [item.as_dict() for item in table.conflicts]
        receipt["unestablished"] = list(table.unestablished)
        receipt["status"] = "dry-run" if dry_run else "complete"
    receipt["elapsed_seconds"] = round((datetime.now(UTC) - started).total_seconds(), 1)
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(json.dumps(receipt, indent=1, sort_keys=True))
    return receipt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--facility", default="iter")
    parser.add_argument("--definitions", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args(argv)
    receipt = build(
        facility=arguments.facility,
        definitions=arguments.definitions,
        receipt_path=arguments.receipt,
        dry_run=arguments.dry_run,
    )
    print(
        json.dumps(
            {
                "status": receipt["status"],
                "distinct_codes": receipt["summary"]["distinct_codes"],
                "entries": receipt["summary"]["entries"],
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
