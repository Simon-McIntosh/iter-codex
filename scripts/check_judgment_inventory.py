#!/usr/bin/env python
"""Check that the SN judgment inventory covers every declared seat and label set.

The inventory document is only useful if it is exhaustive. This script reads
the two authorities the document must cover and refuses a document that omits
any of them:

* every standard-name model seat declared in ``iter_codex/settings.py`` (the
  ``sn-*`` entries of ``MODEL_SECTIONS``);
* every directory under ``docs/evidence/fragments/`` that holds at least one
  file whose name contains ``label``.

An item is present when its name appears inside one of the document's tables.
The script exits non-zero and names each missing item, so a gap is reported
rather than assumed away.

Usage::

    uv run python scripts/check_judgment_inventory.py [DOCUMENT]

The document defaults to ``docs/research/sn-quality-decision-reading-inventory.html``.
"""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

DEFAULT_DOCUMENT = "docs/research/sn-quality-decision-reading-inventory.html"
SETTINGS = "iter_codex/settings.py"
FRAGMENTS = "docs/evidence/fragments"
SEAT_PREFIX = "sn-"


def repo_root(start: Path) -> Path:
    """Return the checkout root that holds *start*, or the working directory."""
    for candidate in (start, *start.parents):
        if (candidate / "iter_codex" / "settings.py").is_file():
            return candidate
    return Path.cwd()


def declared_seats(settings_path: Path) -> list[str]:
    """Return the standard-name model sections declared in settings.py."""
    tree = ast.parse(settings_path.read_text(encoding="utf-8"))
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
        if "MODEL_SECTIONS" not in targets:
            continue
        value = node.value
        if isinstance(value, ast.Call) and value.args:
            value = value.args[0]
        try:
            sections = ast.literal_eval(value)
        except ValueError as exc:  # pragma: no cover - the file is ours
            raise SystemExit(f"cannot read MODEL_SECTIONS: {exc}") from exc
        return sorted(name for name in sections if name.startswith(SEAT_PREFIX))
    raise SystemExit(f"MODEL_SECTIONS not found in {settings_path}")


def label_evidence_dirs(fragments: Path) -> list[str]:
    """Return each top-level evidence directory holding a label-named file."""
    found: set[str] = set()
    for path in fragments.rglob("*"):
        if path.is_file() and "label" in path.name.lower():
            relative = path.relative_to(fragments)
            if relative.parts:
                found.add(relative.parts[0])
    return sorted(found)


def table_text(document: str) -> str:
    """Return the concatenated markup of every table in *document*."""
    return "\n".join(
        re.findall(r"<table\b.*?</table>", document, re.DOTALL | re.IGNORECASE)
    )


def main(argv: list[str]) -> int:
    root = repo_root(Path.cwd())
    document_path = Path(argv[1]) if len(argv) > 1 else root / DEFAULT_DOCUMENT
    if not document_path.is_file():
        print(f"MISSING document: {document_path}")
        return 1

    tables = table_text(document_path.read_text(encoding="utf-8"))
    missing: list[str] = []

    for seat in declared_seats(root / SETTINGS):
        if seat not in tables:
            missing.append(f"seat: {seat}")

    for directory in label_evidence_dirs(root / FRAGMENTS):
        if directory not in tables:
            missing.append(f"label-evidence: {directory}")

    for item in missing:
        print(f"MISSING {item}")

    if missing:
        print(f"FAIL {document_path}: {len(missing)} item(s) absent from its tables")
        return 1

    print(
        f"OK {document_path}: every declared standard-name seat and every "
        "label-bearing evidence directory appears in its tables"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
