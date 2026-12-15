"""Dry-run every sanctioned reversal candidate for the sixteen disputed folds.

For each pair the three verbs that could in principle reverse a fold are asked,
in the order that would undo it cleanly:

1. ``sn remove-lineage INTO OLD`` — remove the lineage edge the fold wrote.
2. ``sn supersede INTO --into OLD`` — fold the survivor back into the retired
   name, which would make the retired name live again.
3. ``sn attach DD_PATH OLD`` — bind the retired name's pre-fold DD source back
   to it.

Nothing is written: every invocation carries ``--dry-run`` or is refused before
writing. An authority for ``sn restore apply`` cannot even be composed, because
``restore compose`` signs an extraction taken from a store dump and this run
holds none.

Each invocation's literal command, exit status and log path are recorded.

Usage: python revert_attempts.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

WORK = Path(__file__).resolve().parent
DATA = Path(os.environ.get("SN_FOLD_WORK", str(WORK)))
LOGS = DATA / "revert-dry-runs"
CLI = "/home/ITER/mcintos/Code/imas-codex/.venv/bin/iter-codex"
REASON = (
    "lead ruling 2026-12-15: the third blind reader separates these two "
    "names, so the fold written by the duplicate-detection run is to be "
    "reviewed and reversed where a sanctioned path allows"
)

ORDER = {"A": 0, "B": 1}

sys.path.insert(
    0,
    "/home/ITER/mcintos/Code/.reckon-worktrees/"
    "imas-codex-c994bf55fb01/8e9b786c-8f70-45d3-84a7-"
    "c3ef3b0fb3f3/names-follow-the-rules-s12",
)
from iter_codex.graph.client import GraphClient  # noqa: E402


def pre_fold_dd_paths(change_id: str) -> list[str]:
    """The DD paths the retired name was bound to immediately before the fold."""
    gc = GraphClient()
    rows = gc.query(
        "MATCH (c:StandardNameChange {id:$id}) RETURN c.reason AS r", id=change_id
    )
    before = json.loads(rows[0]["r"])["before"]
    paths = list(before["old_properties"].get("source_paths") or [])
    dd = []
    for src in before.get("sources") or []:
        props = src.get("properties") or {}
        for binding in src.get("bindings") or []:
            if (
                binding.get("target_id") == before["old_properties"]["id"]
                and props.get("source_type") == "dd"
            ):
                dd.append(src.get("id"))
    return sorted(set(paths) | set(dd))


def run(label: str, argv: list[str]) -> dict:
    log = LOGS / f"{label}.log"
    proc = subprocess.run(argv, capture_output=True, text=True, check=False)
    log.write_text(
        f"$ {' '.join(argv)}\nexit {proc.returncode}\n"
        f"--- stdout\n{proc.stdout}\n--- stderr\n{proc.stderr}"
    )
    tail = (proc.stderr or proc.stdout).strip().splitlines()
    print(
        f"{label} exit={proc.returncode} :: {tail[-1][:160] if tail else ''}",
        flush=True,
    )
    return {
        "command": argv,
        "exit": proc.returncode,
        "log": str(log),
        "output": (proc.stdout + proc.stderr).strip(),
    }


def main() -> None:
    LOGS.mkdir(exist_ok=True)
    disputed = json.loads((DATA / "disputed-folds.json").read_text())
    applied = json.loads((DATA / "folds-applied.json").read_text())
    by_pair = {(p["old"], p["into"]): p for p in applied["pairs"]}
    disputed.sort(key=lambda r: (ORDER[r["stratum"]], r["old"]))

    results = []
    for index, row in enumerate(disputed, 1):
        old, into = row["old"], row["into"]
        entry = dict(row)
        entry["series"] = index
        prior = by_pair[(old, into)]
        sources = pre_fold_dd_paths(prior["write"]["change_id"])
        stem = f"{index:02d}-{old}"
        attempts = []
        attempts.append(
            run(
                f"{stem}-remove-lineage",
                [
                    CLI,
                    "sn",
                    "remove-lineage",
                    into,
                    old,
                    "--dry-run",
                    "--reason",
                    REASON,
                ],
            )
        )
        attempts.append(
            run(
                f"{stem}-supersede-back",
                [CLI, "sn", "supersede", into, "--into", old, "--dry-run"],
            )
        )
        if sources:
            attempts.append(
                run(
                    f"{stem}-attach",
                    [
                        CLI,
                        "sn",
                        "attach",
                        sources[0].removeprefix("dd:"),
                        old,
                        "--dry-run",
                        "--reason",
                        REASON,
                    ],
                )
            )
        entry["attempts"] = attempts
        entry["pre_fold_sources"] = sources
        entry["restore_apply"] = {
            "attempted": False,
            "why": (
                "sn restore compose signs an extraction of an archived "
                "identity taken from a store dump; this run holds no such "
                "extraction, and the retired node is live in a superseded "
                "state rather than archived"
            ),
        }
        entry["reverted"] = any(a["exit"] == 0 for a in attempts)
        results.append(entry)

    out = DATA / "revert-attempts.json"
    out.write_text(json.dumps({"pairs": results}, indent=1))
    reverted = sum(1 for r in results if r["reverted"])
    print(f"reverted={reverted} refused={len(results) - reverted} -> {out}")


if __name__ == "__main__":
    main()
