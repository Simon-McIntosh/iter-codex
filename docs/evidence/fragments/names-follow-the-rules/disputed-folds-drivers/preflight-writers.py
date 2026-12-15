"""Refuse the write unless every other standard-name writer is provably quiet.

The preflight reads three things and refuses on any of them: the standard-name
change rows the graph holds for the last ten minutes, the live crew runs of this
project, and the scheduler queue. It fails closed — a probe that cannot be run,
a row it cannot read, and an empty reading it cannot tell from a failed one each
exit non-zero and stop the write, rather than being recorded and passed over.

The earlier version of this check read `plan` with a bare subscript, so one row
without the key discarded every row and left an error string where the reading
should have been, while the process exited 0. It also counted change rows by a
property the ledger does not carry, so a busy graph counted as zero. Both are
fixed here and neither can recur silently: every read either returns a reading
or raises.

Usage:
  python preflight-writers.py                     # live probes
  python preflight-writers.py --live-json FILE    # recorded live view, live graph and queue
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

WORK = Path(__file__).resolve().parent
DATA = Path(os.environ.get("SN_FOLD_WORK", str(WORK)))
sys.path.insert(0, str(WORK))

from apply_supersedes import PreflightError, preflight  # noqa: E402


def main() -> int:
    live_json = None
    if "--live-json" in sys.argv:
        live_json = sys.argv[sys.argv.index("--live-json") + 1]
    out = DATA / (
        Path(live_json).stem + "-record.json"
        if live_json
        else "preflight-revert-writers.json"
    )
    try:
        checks = preflight(live_json)
    except PreflightError as exc:
        record = {"ok": False, "error": str(exc), "live_json": live_json}
        out.write_text(json.dumps(record, indent=1))
        print(json.dumps(record, indent=1))
        print("REFUSED: a probe could not be read")
        return 1
    out.write_text(json.dumps(checks, indent=1))
    print(json.dumps(checks, indent=1))
    print(f"written {out}")
    if not checks["ok"]:
        print("REFUSED: another standard-name writer is live or was recently")
        return 1
    print("PASSED: no other standard-name writer found")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
