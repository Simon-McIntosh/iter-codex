"""Check the plant control's own guards, with no graph anywhere in reach.

The control deleted 84 nodes from the shared graph because its removal matched
identifiers by substring and its default placement was live. Both are repaired,
and this script tests the repair rather than asserting it: it reads the control's
source for any pattern-matching operator, drives its address guard with a
loopback address, a non-loopback address and the address the active graph
resolves to, and hands the control a live request to see it refused. Nothing here
opens a connection, so it can run on a node that has no graph at all.

    pilot-plant-control-guard-check.py --out <record.json>
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

CONTROL = Path(__file__).with_name("pilot-plant-control.py")

# Every operator that answers "does this string appear in that one". A removal
# built from any of them selects its own targets, which is the defect.
PATTERNS = {
    "CONTAINS": re.compile(r"\bCONTAINS\b"),
    "STARTS WITH": re.compile(r"\bSTARTS\s+WITH\b", re.IGNORECASE),
    "ENDS WITH": re.compile(r"\bENDS\s+WITH\b", re.IGNORECASE),
    "regex match": re.compile(r"\s=~\s"),
}


def load():
    spec = importlib.util.spec_from_file_location("pilot_plant_control", CONTROL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def refusal(module, uri: str, shared: str | None) -> str | None:
    """The message the control would exit with for this address, or None."""
    module.shared_address = lambda: shared
    try:
        module.assert_disposable(uri)
    except SystemExit as refused:
        return str(refused)
    return None


def cli(argv: list[str]) -> tuple[int, str]:
    completed = subprocess.run(
        [sys.executable, str(CONTROL), *argv],
        capture_output=True,
        text=True,
        # the check must not inherit an address for a shared graph
        env={"PATH": "/usr/bin:/bin", "HOME": "/nonexistent"},
    )
    return completed.returncode, (completed.stderr or completed.stdout).strip()[-400:]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    source = CONTROL.read_text()
    found = {name: len(rx.findall(source)) for name, rx in PATTERNS.items()}
    module = load()

    shared = "bolt://98dci4-gpu-0002:7687"
    cases = {
        "loopback_accepted": refusal(module, "bolt://127.0.0.1:7688", shared) is None,
        "shared_address_refused": refusal(module, shared, shared) is not None,
        "remote_address_refused": refusal(module, "bolt://98dci4-clu-2018:7687", None)
        is not None,
    }
    live_code, live_output = cli(["--mode", "live", "--out", "/dev/null"])
    no_dump_code, no_dump_output = cli(["--out", "/dev/null"])

    checks = {
        **{
            f"no_{name.replace(' ', '_')}_operator": count == 0
            for name, count in found.items()
        },
        **cases,
        "live_mode_refused": live_code != 0 and "disposable" in live_output,
        "missing_dump_refused": no_dump_code != 0 and "--dump" in no_dump_output,
    }
    record = {
        "control": str(CONTROL.relative_to(CONTROL.parents[3])),
        "runs_with_no_graph": True,
        "pattern_operators_found": found,
        "address_cases": {
            "loopback_accepted": cases["loopback_accepted"],
            "shared_address_refused": cases["shared_address_refused"],
            "remote_address_refused": cases["remote_address_refused"],
        },
        "cli_cases": {
            "live_mode": {"exit": live_code, "output": live_output},
            "missing_dump": {"exit": no_dump_code, "output": no_dump_output},
        },
        "checks": checks,
        "ok": all(checks.values()),
    }
    Path(args.out).write_text(json.dumps(record, indent=1) + "\n")
    print(
        json.dumps(
            {
                "ok": record["ok"],
                "failed": sorted(k for k, v in checks.items() if not v),
            },
            indent=1,
        )
    )
    raise SystemExit(0 if record["ok"] else 1)


if __name__ == "__main__":
    main()
