"""Dump the family corpus the consistency question study reads, from the graph.

The study asks a family-consistency question of several decision models. Every
arm must see byte-identical state, so the graph is read once, here, and every
later measurement reads this file. A corpus read per arm would let a graph
change between arms masquerade as a model difference.

Each family carries its parent, domain and members with the fields a reader may
be shown: id, definition, documentation, unit, source paths and the lossless
grammar segments parsed from the id. Nothing is filtered here; the study's
context levels decide what a given arm is shown.

Usage:
    python family-consistency-corpus.py [--out family-consistency-corpus.json]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LABELS = HERE.parent / "decision-reading-lifts-sn-quality/family-verdicts-labels.json"
PLANTED = HERE / "family-consistency-planted.json"
DEFAULT_OUT = HERE / "family-consistency-corpus.json"


def _family_names() -> list[str]:
    labelled = [item["family"] for item in json.loads(LABELS.read_text())["items"]]
    planted = {key.split(":", 1)[1] for key in json.loads(PLANTED.read_text())}
    return sorted(set(labelled) | planted)


def _grammar(name: str) -> dict | None:
    from iter_codex.standard_names import grammar_adapter

    try:
        parsed = grammar_adapter.parse_canonical_name(name)
        return grammar_adapter._ir_payload(parsed.ir)
    except Exception:  # an id the public grammar cannot parse is recorded as such
        return None


def _family_record(family) -> dict:
    return {
        "family": family.parent,
        "domain": family.domain,
        "group_members": list(family.group_members),
        "members": [
            {
                "id": member.id,
                "definition": member.description,
                "documentation": member.documentation,
                "unit": member.unit,
                "source_paths": list(member.source_paths),
                "grammar": _grammar(member.id),
            }
            for member in family.members
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    from iter_codex.graph.client import GraphClient
    from iter_codex.standard_names import family_consistency as fc

    names = _family_names()
    gc = GraphClient()
    records = []
    failures = []
    for name in names:
        try:
            family = fc.read_family(name, gc)
        except Exception as exc:
            failures.append({"family": name, "error": f"{type(exc).__name__}: {exc}"})
            continue
        records.append(_family_record(family))

    payload = {
        "schema": "family-consistency-corpus",
        "source": {
            "labels": str(LABELS.relative_to(HERE.parent.parent.parent)),
            "planted": str(PLANTED.relative_to(HERE.parent.parent.parent)),
            "reader": "iter_codex.standard_names.family_consistency.read_family",
        },
        "families": records,
        "failures": failures,
    }
    digest = hashlib.sha256(
        json.dumps(payload["families"], sort_keys=True).encode()
    ).hexdigest()
    payload["sha256"] = digest
    args.out.write_text(json.dumps(payload, indent=1, sort_keys=False) + "\n")
    print(f"families {len(records)} failures {len(failures)} sha256 {digest}")
    for failure in failures:
        print(f"FAILED {failure['family']}: {failure['error']}")
    return 0 if records else 1


if __name__ == "__main__":
    sys.exit(main())
