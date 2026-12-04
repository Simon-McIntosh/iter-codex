"""Read every live standard name once with the adopted whole-rule reader.

Read-only against the live graph. Writes the committed record, a JSON-lines
file of every name's full verdict state (long enough that it lives in the run
directory), and the spend against the ceiling.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from iter_codex.standard_names.audits import live_name_rows
from iter_codex.standard_names.name_reading import (
    ADOPTED_MODEL,
    ADOPTED_RULES_VERSION,
    build_adopted_read,
    rules_version,
    whole_rule_question,
)

HERE = Path(__file__).resolve().parent
NAME = "decision-reading-lifts-sn-quality-s2"
RECORD = HERE / f"{NAME}.json"
REPO = HERE.parents[3]
RULES_FILE = REPO / "iter_codex/llm/config/sn_composition_rules.yaml"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def question_sha256() -> str:
    text = whole_rule_question()["breaks"]["instructions"]
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_states(states, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for state in states:
            handle.write(json.dumps(state.to_dict(), ensure_ascii=False) + "\n")
    return sha256_file(path)


def build_record(reading, *, states_sha: str, states_path: Path, limit: int | None):
    record = reading.to_record(ceiling_usd=5.0)
    record["node"] = NAME
    record["status"] = "partial" if limit else "complete"
    record["population"] = {
        "live_names": reading.live_names,
        "limit": limit,
        "graph": "live names in the reading stages the rules reader reads",
    }
    record["design"]["rules_file"] = {
        "path": str(RULES_FILE),
        "sha256": sha256_file(RULES_FILE),
    }
    record["design"]["question"] = "one whole-rule question per name"
    record["design"]["model"] = ADOPTED_MODEL
    record["design"]["adopted_rules_version"] = ADOPTED_RULES_VERSION
    record["states"] = {
        "path": str(states_path),
        "sha256": states_sha,
        "note": "every name's full state, in the run directory",
    }
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--states", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out", type=Path, default=RECORD)
    args = parser.parse_args()

    rows = live_name_rows()
    if args.limit:
        rows = rows[: args.limit]
    reading = build_adopted_read(
        rows,
        workers=args.workers,
        checkpoint=args.checkpoint,
        rules_version_value=rules_version(),
    )
    states_sha = write_states(reading.states, args.states)
    record = build_record(
        reading,
        states_sha=states_sha,
        states_path=args.states,
        limit=args.limit,
    )
    args.out.write_text(
        json.dumps(record, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(record["counts_by_result"]))
    print(json.dumps(record["spend"]))


if __name__ == "__main__":
    main()
