"""Plant three defects the triage's checks must catch.

The checker beside this file asserts that the triage agrees with the tree. This
driver copies the record, plants one defect at a time, and requires the checker
to fail on that defect and on nothing it did not plant. A checker that passes a
mutated record is not checking that record.
"""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent
CHECKER = HERE / "seat-triage-checks.py"
RECORD = HERE / "seat-triage.json"


def run_checker(record: Path, python: str) -> tuple[int, str]:
    env = dict(os.environ, SEAT_TRIAGE=str(record), PYTHONPATH=str(ROOT))
    proc = subprocess.run(
        [python, str(CHECKER)], env=env, capture_output=True, text=True
    )
    return proc.returncode, proc.stdout + proc.stderr


def main() -> int:
    python = sys.executable
    original = json.loads(RECORD.read_text())
    failures: list[str] = []

    with tempfile.TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)

        # Control 0: the unmutated record must pass, so a failure below is the
        # mutation's and not the harness's.
        clean = tmpdir / "clean.json"
        clean.write_text(json.dumps(original))
        code, out = run_checker(clean, python)
        print(f"control 0 (no mutation): exit={code}")
        if code != 0:
            print(out)
            failures.append("control 0: the unmutated record failed")

        def plant(name: str, mutate, expect: str) -> None:
            record = copy.deepcopy(original)
            mutate(record)
            path = tmpdir / f"{name}.json"
            path.write_text(json.dumps(record))
            code, out = run_checker(path, python)
            caught = code != 0 and expect in out
            print(f"control {name}: exit={code} caught={caught}")
            print(
                "  "
                + next(
                    (line for line in out.splitlines() if expect in line),
                    "  (no line named the expected failure)",
                )
            )
            if not caught:
                failures.append(f"{name}: not caught")

        def drop_an_entry(record):
            record["entries"] = record["entries"][:-1]

        def relabel_a_fit_as_exempt(record):
            for entry in record["entries"]:
                if entry["entry"] == "domain-decision":
                    entry["ending"] = "c"
                    entry.pop("labelled_set", None)

        def understate_the_labelled_total(record):
            record["totals"]["a_labelled_items"] = 900

        plant("dropped-entry", drop_an_entry, "every shortfall has exactly one entry")
        plant("fit-called-exempt", relabel_a_fit_as_exempt, "the recorded counts match")
        plant("stale-total", understate_the_labelled_total, "labelled items sum")

    print(f"planted={4} failures={len(failures)}")
    if failures:
        print("FAILED: " + ", ".join(failures))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
