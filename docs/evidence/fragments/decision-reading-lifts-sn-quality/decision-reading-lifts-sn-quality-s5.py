"""Keep the catalog quality ledger: one row per catalog reading, by rules version.

The ledger answers what a single reading cannot: whether the catalog's measured
quality is moving, and what moved it. Each row records the reading's date, the
rules version it was read at, the reader and its threshold, how many live names
were read, and what it found — breaks by rule for a name reading, defective
descriptions by kind for a description reading. A row is appended whenever a
reading is made, so the series grows without editing earlier rows.

Subcommands
-----------
``build``
    Regenerate the committed rules-version history from the rules file's git
    history, then write the ledger from the committed reading records.
``append``
    Derive one row from a reading record and append it to the ledger. Refuses a
    row whose reading is already present, so a re-run does not double count.
``check``
    Validate the ledger. Exits non-zero and names the failing check when a row's
    rules version is absent from the rules file's history, when a required field
    is missing or malformed, or when the recorded history no longer contains the
    rules file's current version.
``plant-negative-control``
    Copy the ledger and add a row whose rules version never existed, then exit
    zero. Running ``check`` on that copy must exit non-zero.

The rules file's history is committed as a snapshot so the check needs no git
at read time; ``build`` regenerates it and the check fails if it goes stale
against the rules file's current version.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

from iter_codex.llm.prompt_loader import composition_rules_version

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
RULES_FILE = REPO / "iter_codex/llm/config/sn_composition_rules.yaml"
LEDGER = HERE / "decision-reading-lifts-sn-quality-s5-ledger.json"
HISTORY = HERE / "decision-reading-lifts-sn-quality-s5-rules-history.json"
REPAIR = HERE.parent / "names-follow-the-rules"

#: Every catalog reading the two reading stages have made, with the metadata a
#: reading record does not carry on its own. A new reading is added here for a
#: rebuild, or appended directly with ``append``.
READINGS = [
    {
        "record": REPAIR / "catalog-reading.json",
        "kind": "names",
        "date": "2026-11-29",
        "reader": "deterministic rules reader",
        "threshold": 0.0,
        "threshold_basis": "any rule finding breaks the name",
    },
    {
        "record": REPAIR / "catalog-rereading.json",
        "kind": "names",
        "date": "2026-12-01",
        "reader": "deterministic rules reader",
        "threshold": 0.0,
        "threshold_basis": "any rule finding breaks the name",
    },
    {
        "record": REPAIR / "catalog-model-reading.json",
        "kind": "names",
        "date": "2026-12-03",
        "reader": "string rules pre-filter plus a model read of every name",
        "threshold": None,
        "threshold_basis": "categorical model verdict; no scalar threshold",
    },
    {
        "record": HERE / "description-reading.json",
        "kind": "descriptions",
        "date": "2026-12-03",
        "reader": "liquid/d1.3-ultra",
        "threshold": 0.20358329293065122,
        "threshold_basis": "probability threshold fixed on the labelled set",
    },
    {
        "record": HERE / "decision-reading-lifts-sn-quality-s2.json",
        "kind": "names",
        "date": "2026-12-04",
        "reader": "perplexity/pplx-decider-v1.2",
        "threshold": 0.21402409799709335,
        "threshold_basis": "probability threshold fixed on the labelled set",
    },
]

#: Fields every row carries, whatever its kind.
REQUIRED_FIELDS = (
    "reading_id",
    "date",
    "kind",
    "rules_version",
    "reader",
    "threshold",
    "threshold_basis",
    "live_names_read",
    "source_record",
)


def relative(path: Path) -> str:
    """A repository-relative path, so the ledger does not pin a workstation.

    A record outside the repository keeps its absolute path: it is a reading
    artifact from a run directory rather than a committed input.
    """
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(REPO.resolve()))
    except ValueError:
        return str(resolved)


def rules_file_version() -> str:
    """The rules version read through the loader the pipeline itself uses."""
    return composition_rules_version()


def rules_version_history() -> dict[str, str]:
    """Every version the rules file ever declared, with the commit that raised it.

    Read from the file's own git history, so a version can only enter the record
    by having existed. The current version is always included, which covers an
    uncommitted bump.
    """
    log = subprocess.run(
        [
            "git",
            "-C",
            str(REPO),
            "log",
            "--follow",
            "--format=%H",
            "-p",
            "--",
            relative(RULES_FILE),
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    history: dict[str, str] = {}
    commit = ""
    for line in log.splitlines():
        if re.fullmatch(r"[0-9a-f]{40}", line):
            commit = line
            continue
        # A version is introduced by an added line. A removed line names the
        # version a later commit replaced, so it belongs to the earlier commit
        # that added it, which this backward walk reaches further down.
        match = re.match(r'^\+version:\s*"?([0-9][0-9.]*)"?\s*$', line)
        if match:
            history.setdefault(match.group(1), commit[:12])
    history.setdefault(rules_file_version(), "working tree")
    return dict(
        sorted(
            history.items(), key=lambda item: tuple(int(p) for p in item[0].split("."))
        )
    )


def _version_key(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in re.findall(r"\d+", version)) or (0,)


def _order(row: dict[str, Any]) -> tuple[str, int, tuple[int, ...]]:
    return (
        row["date"],
        {"names": 0, "descriptions": 1}.get(row["kind"], 2),
        _version_key(row["rules_version"]),
    )


def _rule_counts(record: dict[str, Any]) -> dict[str, int]:
    counts = record["counts_by_rule"]
    flattened: dict[str, int] = {}
    for rule, value in counts.items():
        if isinstance(value, dict):
            flattened[rule] = int(value.get("breaking", 0))
        else:
            flattened[rule] = int(value)
    return flattened


def row_from_record(
    record: dict[str, Any],
    *,
    kind: str,
    date: str,
    reader: str,
    threshold: float | None,
    threshold_basis: str,
    source_record: str,
) -> dict[str, Any]:
    """One ledger row, derived from the reading record and the reading's metadata."""
    if kind == "names":
        live = int(record["population"]["live_names"])
        breaks_by_rule = _rule_counts(record)
        breaks_total = int(record["counts_by_result"]["breaks_a_rule"])
        descriptions_by_kind = None
        defective_total = None
        defective_without_kind = None
        rules_version = str(
            record.get("rules_version") or record["design"]["rules_version"]
        )
    elif kind == "descriptions":
        live = int(record["live"]["read"])
        breaks_by_rule = None
        descriptions_by_kind = {
            name: count
            for name, count in record["live"]["by_kind"].items()
            if name not in {"conforms", "unknown"}
        }
        breaks_total = None
        defective_total = int(record["live"]["flagged"])
        defective_without_kind = int(
            record["live"].get("flagged_without_a_defect_kind", 0)
        )
        rules_version = str(record["rules_version"])
    else:
        raise SystemExit(f"unknown reading kind: {kind!r}")
    return {
        "reading_id": f"{kind}-{date}-{rules_version}",
        "date": date,
        "kind": kind,
        "rules_version": rules_version,
        "reader": reader,
        "threshold": threshold,
        "threshold_basis": threshold_basis,
        "live_names_read": live,
        "breaks_by_rule": breaks_by_rule,
        "breaks_total": breaks_total,
        "descriptions_defective_by_kind": descriptions_by_kind,
        "descriptions_defective_total": defective_total,
        "descriptions_defective_without_kind": defective_without_kind,
        "source_record": source_record,
    }


def build_ledger() -> dict[str, Any]:
    history = rules_version_history()
    HISTORY.write_text(
        json.dumps(
            {
                "rules_file": relative(RULES_FILE),
                "current_version": rules_file_version(),
                "versions": history,
            },
            indent=1,
        )
        + "\n",
        encoding="utf-8",
    )
    rows = []
    for reading in READINGS:
        record = json.loads(reading["record"].read_text(encoding="utf-8"))
        rows.append(
            row_from_record(
                record,
                kind=reading["kind"],
                date=reading["date"],
                reader=reading["reader"],
                threshold=reading["threshold"],
                threshold_basis=reading["threshold_basis"],
                source_record=relative(reading["record"]),
            )
        )
    rows.sort(key=_order)
    return {
        "ledger": "catalog readings, one row per reading, ordered by date",
        "rules_file": relative(RULES_FILE),
        "rules_version_history": relative(HISTORY),
        "rows": rows,
    }


def load_ledger(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def failures(ledger: dict[str, Any], history: dict[str, Any]) -> list[str]:
    """Every check the ledger fails, each naming the check that fired."""
    problems: list[str] = []
    known = history.get("versions", {})
    current = rules_file_version()
    if current not in known:
        problems.append(
            f"history_covers_current_version: rules file is at {current}, "
            f"absent from the recorded history ({', '.join(known)})"
        )
    rows = ledger.get("rows")
    if not isinstance(rows, list) or not rows:
        problems.append("rows_present: the ledger has no rows")
        return problems
    seen: set[str] = set()
    for index, row in enumerate(rows):
        label = row.get("reading_id", f"row {index}")
        missing = [field for field in REQUIRED_FIELDS if field not in row]
        if missing:
            problems.append(f"required_fields: {label} is missing {', '.join(missing)}")
            continue
        if row["reading_id"] in seen:
            problems.append(f"reading_ids_unique: {label} appears twice")
        seen.add(row["reading_id"])
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(row["date"])):
            problems.append(f"date_is_iso: {label} has date {row['date']!r}")
        version = str(row["rules_version"])
        if version not in known:
            problems.append(
                f"rules_version_in_history: {label} records rules version "
                f"{version!r}, absent from the history of {ledger.get('rules_file')} "
                f"({', '.join(known)})"
            )
        if not str(row["reader"]).strip():
            problems.append(f"reader_named: {label} has no reader")
        live = row["live_names_read"]
        if not isinstance(live, int) or live <= 0:
            problems.append(f"live_names_read_positive: {label} records {live!r}")
        if row["threshold"] is not None and not isinstance(
            row["threshold"], (int, float)
        ):
            problems.append(
                f"threshold_numeric_or_null: {label} records {row['threshold']!r}"
            )
        if row["kind"] == "names":
            counts = row.get("breaks_by_rule")
            if not isinstance(counts, dict) or not counts:
                problems.append(f"breaks_by_rule_present: {label} has none")
            elif any(not isinstance(v, int) or v < 0 for v in counts.values()):
                problems.append(f"breaks_by_rule_counts: {label} has a non-count value")
        elif row["kind"] == "descriptions":
            counts = row.get("descriptions_defective_by_kind")
            if not isinstance(counts, dict) or not counts:
                problems.append(f"descriptions_by_kind_present: {label} has none")
        else:
            problems.append(f"kind_recognised: {label} has kind {row['kind']!r}")
    return problems


def check(path: Path) -> int:
    ledger = load_ledger(path)
    history = load_ledger(HISTORY)
    problems = failures(ledger, history)
    for problem in problems:
        print(f"FAIL {problem}", file=sys.stderr)
    rows = len(ledger["rows"])
    if problems:
        # A result-count line closes every run, so a log of a failed check
        # states the count the same way a passing one does.
        print(
            f"checked {rows} rows against {len(history['versions'])} rules versions: "
            f"{len(problems)} failed"
        )
        return 1
    print(
        f"checked {rows} rows against {len(history['versions'])} rules versions: "
        "0 failed"
    )
    return 0


def append(args: argparse.Namespace) -> int:
    ledger = load_ledger(args.ledger)
    record = json.loads(Path(args.record).read_text(encoding="utf-8"))
    row = row_from_record(
        record,
        kind=args.kind,
        date=args.date,
        reader=args.reader,
        threshold=args.threshold,
        threshold_basis=args.threshold_basis,
        source_record=relative(Path(args.record)),
    )
    if any(existing["reading_id"] == row["reading_id"] for existing in ledger["rows"]):
        print(f"row already recorded: {row['reading_id']}")
        return 0
    ledger["rows"].append(row)
    ledger["rows"].sort(key=_order)
    args.ledger.write_text(json.dumps(ledger, indent=1) + "\n", encoding="utf-8")
    print(f"appended {row['reading_id']}")
    return 0


def plant_negative_control(args: argparse.Namespace) -> int:
    ledger = load_ledger(args.ledger)
    planted = json.loads(json.dumps(ledger["rows"][-1]))
    planted["reading_id"] = "names-2026-12-05-9.9"
    planted["date"] = "2026-12-05"
    planted["rules_version"] = "9.9"
    planted["source_record"] = "planted by plant-negative-control"
    ledger["rows"].append(planted)
    Path(args.out).write_text(json.dumps(ledger, indent=1) + "\n", encoding="utf-8")
    print(f"planted a row at rules version 9.9 in {args.out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("build", help="regenerate the history and the ledger")

    check_parser = sub.add_parser("check", help="validate the ledger")
    check_parser.add_argument("--ledger", type=Path, default=LEDGER)

    append_parser = sub.add_parser(
        "append", help="append one row from a reading record"
    )
    append_parser.add_argument("--record", required=True)
    append_parser.add_argument(
        "--kind", required=True, choices=("names", "descriptions")
    )
    append_parser.add_argument("--date", required=True)
    append_parser.add_argument("--reader", required=True)
    append_parser.add_argument("--threshold", type=float, default=None)
    append_parser.add_argument("--threshold-basis", required=True)
    append_parser.add_argument("--ledger", type=Path, default=LEDGER)

    plant_parser = sub.add_parser(
        "plant-negative-control", help="write a ledger with a bogus row"
    )
    plant_parser.add_argument("--ledger", type=Path, default=LEDGER)
    plant_parser.add_argument("--out", type=Path, required=True)

    args = parser.parse_args(argv)
    if args.command == "build":
        registry = build_ledger()
        LEDGER.write_text(json.dumps(registry, indent=1) + "\n", encoding="utf-8")
        print(f"wrote {LEDGER} with {len(registry['rows'])} rows")
        return 0
    if args.command == "check":
        return check(args.ledger)
    if args.command == "append":
        return append(args)
    if args.command == "plant-negative-control":
        return plant_negative_control(args)
    raise SystemExit(f"unknown command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
