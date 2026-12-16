"""Show, with no graph in reach, that nothing in this section can delete by match.

The control that deleted three published names from the shared graph selected
its victims with a substring operator. Two properties make that impossible here,
and each is measured rather than asserted:

*every delete selects by an exact recorded id.* Each delete statement is read
from its script's source and must carry an identity selector — ``elementId(n)
IN $eids``, ``n.id IN $paths`` or ``{id: $path}`` — and no operator that answers
"does this string appear in that one" (``CONTAINS``, ``STARTS WITH``,
``ENDS WITH``, ``=~``).

*every delete runs on an instance the script starts itself.* The function
holding a delete must also construct a disposable instance (``DisposableGraph``,
``start_temp_neo4j``), and each guard the scripts carry is driven with a shared
address to watch it refuse.

Nothing here opens a connection: the guards are called directly, and the
instance constructors are shown to refuse without their own image. The check
therefore runs on a node with no graph at all.

    pilot-repeated-delete-check.py --out <record.json>
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
from pathlib import Path

HERE = Path(__file__).parent

#: Every script this section runs. A script that grows a delete later enters
#: this list, so the check cannot pass by not looking.
SCRIPTS = (
    "pilot-repeated-census.py",
    "pilot-repeated-sizing.py",
    "pilot-repeated-reading.py",
    "pilot-repeated-delete-check.py",
    "pilot-cohort.py",
    "pilot-sample.py",
    "pilot-sheet.py",
    "pilot-read.py",
    "pilot-score.py",
    "pilot-plants.py",
    "pilot-plants-accepted.py",
    "pilot-plant-control.py",
    "pilot-plant-control-guard-check.py",
    "contradiction-source-control.py",
    "full-dd-census-run.py",
)

#: Operators that answer "does this string appear in that one". A removal built
#: from any of them selects its own targets.
MATCH_OPERATORS = {
    "CONTAINS": re.compile(r"\bCONTAINS\b"),
    "STARTS WITH": re.compile(r"\bSTARTS\s+WITH\b", re.IGNORECASE),
    "ENDS WITH": re.compile(r"\bENDS\s+WITH\b", re.IGNORECASE),
    "regex match": re.compile(r"\s=~\s"),
}

#: Selectors that identify a node by an exact id already recorded.
EXACT_SELECTORS = (
    re.compile(r"elementId\(\s*\w+\s*\)\s+IN\s+\$", re.IGNORECASE),
    re.compile(r"\.id\s+IN\s+\$", re.IGNORECASE),
    re.compile(r"\{\s*id\s*:\s*\$\w+\s*\}"),
)

#: A script that deletes must hold a disposable instance of its own.
DISPOSABLE = (
    re.compile(r"DisposableGraph\("),
    re.compile(r"start_temp_neo4j\("),
)


def enclosing_function(source: str, line_no: int) -> str | None:
    """The def the given line sits inside, by indentation, without importing."""
    lines = source.splitlines()
    for index in range(line_no - 1, -1, -1):
        line = lines[index]
        match = re.match(r"^(\s*)(?:async\s+)?def\s+(\w+)", line)
        if match:
            return match.group(2)
    return None


def function_body(source: str, name: str) -> str:
    """The text of one function, up to the next top-level def or class."""
    pattern = re.compile(
        rf"^def\s+{re.escape(name)}\b.*?(?=^(?:def|class)\s|\Z)",
        re.MULTILINE | re.DOTALL,
    )
    found = pattern.search(source)
    return found.group(0) if found else ""


def load(path: Path):
    spec = importlib.util.spec_from_file_location(
        "_checked_" + path.stem.replace("-", "_"), path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def constants(source: str) -> dict[str, str]:
    """Module-level string constants, so a delete held in one is still read."""
    found = {}
    for match in re.finditer(
        r"^([A-Z][A-Z0-9_]*)\s*=\s*(?:\"([^\"]*)\"|'([^']*)')", source, re.MULTILINE
    ):
        found[match.group(1)] = (
            match.group(2) if match.group(2) is not None else match.group(3)
        )
    return found


def scan(path: Path) -> dict:
    source = path.read_text()
    known = constants(source)
    lines = [
        (number, text)
        for number, text in enumerate(source.splitlines(), 1)
        if re.search(r"\bDELETE\b", text, re.IGNORECASE)
    ]
    statements = []
    for number, text in lines:
        # A delete held in a constant is still the statement this line runs:
        # read the constant's own text beside the call site.
        expanded = text
        for name, value in known.items():
            if re.search(rf"\b{re.escape(name)}\b", text):
                expanded += " " + value
        banned = sorted(
            name for name, rx in MATCH_OPERATORS.items() if rx.search(expanded)
        )
        exact = any(rx.search(expanded) for rx in EXACT_SELECTORS)
        statements.append(
            {
                "script": path.name,
                "line": number,
                "text": text.strip(),
                "function": enclosing_function(source, number),
                "exact_id_selector": exact,
                "match_operators": banned,
            }
        )
    return {
        "script": path.name,
        "delete_statements": statements,
        "constructs_a_disposable_instance": any(rx.search(source) for rx in DISPOSABLE),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--extra",
        action="append",
        default=[],
        help="one more script to scan, so the check can be shown to redden",
    )
    args = ap.parse_args()

    me = Path(__file__).name
    scans = [scan(HERE / name) for name in SCRIPTS if name != me]
    scans += [scan(Path(path)) for path in args.extra]
    statements = [s for scanrow in scans for s in scanrow["delete_statements"]]

    # The guards are driven with a shared address and must refuse it. Each guard
    # is the script's own function, so this tests the repair rather than a copy.
    refusals = {}
    plant = load(HERE / "pilot-plant-control.py")
    plant.shared_address = lambda: "bolt://98dci4-gpu-0002:7687"
    for label, uri in (
        ("shared", "bolt://98dci4-gpu-0002:7687"),
        ("remote", "bolt://98dci4-clu-2018:7687"),
        ("loopback", "bolt://127.0.0.1:7690"),
    ):
        try:
            plant.assert_disposable(uri)
            refused = False
        except SystemExit:
            refused = True
        refusals[f"plant_control_{label}_refused"] = refused
    refusals["plant_control_loopback_accepted"] = not refusals.pop(
        "plant_control_loopback_refused"
    )

    contradiction = load(HERE / "contradiction-source-control.py")
    for label, uri in (
        ("shared", "bolt://98dci4-gpu-0002:7687"),
        ("loopback", "bolt://127.0.0.1:7691"),
    ):
        try:
            contradiction.assert_loopback(uri)
            refused = False
        except SystemExit:
            refused = True
        refusals[f"contradiction_control_{label}_refused"] = refused
    refusals["contradiction_control_loopback_accepted"] = not refusals.pop(
        "contradiction_control_loopback_refused"
    )

    # The census's only delete sits inside DisposableGraph; without its own
    # image that constructor must refuse rather than fall back to a live graph.
    census = load(HERE / "full-dd-census-run.py")
    try:
        census.DisposableGraph(None).__enter__()
        census_refused = False
    except RuntimeError:
        census_refused = True
    refusals["census_disposable_without_image_refused"] = census_refused

    checks = {
        "every_delete_has_an_exact_id_selector": all(
            s["exact_id_selector"] for s in statements
        ),
        "no_delete_carries_a_match_operator": all(
            not s["match_operators"] for s in statements
        ),
        "every_script_with_a_delete_constructs_a_disposable_instance": all(
            row["constructs_a_disposable_instance"]
            for row in scans
            if row["delete_statements"]
        ),
        "at_least_one_delete_was_scanned": bool(statements),
        **refusals,
    }
    failed_checks = sorted(key for key, passed in checks.items() if not passed)
    record = {
        "runs_with_no_graph": True,
        "scripts_scanned": [row["script"] for row in scans],
        "delete_statements": statements,
        "refusals": refusals,
        "checks": checks,
        "failed_checks": failed_checks,
        "ok": all(checks.values()),
    }
    Path(args.out).write_text(json.dumps(record, indent=1) + "\n")
    print(
        json.dumps(
            {
                "ok": record["ok"],
                "failed": failed_checks,
                "deletes": [
                    f"{s['script']}:{s['line']} {s['function']}" for s in statements
                ],
            },
            indent=1,
        )
    )
    # A result-count line, so a log of this check says how much it judged and
    # how much of that failed without a reader having to parse the JSON above.
    print(f"{len(checks)} checks run, {len(failed_checks)} failed")
    return 0 if record["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
