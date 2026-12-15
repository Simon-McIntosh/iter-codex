"""Fold the reader-confirmed pairs through the sanctioned supersede path.

Every fold runs its dry run first and its refusals are recorded as read. A pair
the dry run refuses is not attempted. After the writes, each fold is verified by
reading back the survivor's producing sources and the retired name's stage and
lineage.

The preflight records what was checked for other standard-name writers: the
change rows the graph holds for the last ten minutes, the queue, and the live
crew runs, all printed before the first write.

Usage: python apply_supersedes.py [--apply]
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

REPO = Path(
    "/home/ITER/mcintos/Code/.reckon-worktrees/imas-codex-c994bf55fb01/"
    "8e9b786c-8f70-45d3-84a7-c3ef3b0fb3f3/names-follow-the-rules-s12"
)
sys.path.insert(0, str(REPO))

from iter_codex.graph.client import GraphClient  # noqa: E402
from iter_codex.standard_names.edit import supersede_into  # noqa: E402

WORK = Path(__file__).resolve().parent
DATA = Path(os.environ.get("SN_FOLD_WORK", str(WORK)))
APPLY = "--apply" in sys.argv


class PreflightError(RuntimeError):
    """A probe could not be read, so its answer is unknown and the write is refused."""


RUN = "r-20261208T000657585479-names-follow-the-rules-s12"
WRITER_PLANS = ("names-follow-the-rules", "sn-full-dd-continuation")
# A review or investigate node resolves to a read-only sandbox and is not
# execution-capable, so it cannot write a standard name whatever plan it serves.
READ_ONLY_ROLES = ("review", "investigate")


def _call(args: list[str]) -> str:
    """Run one probe, fail closed on anything but clean output."""
    proc = subprocess.run(args, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise PreflightError(
            f"{' '.join(args)} exited {proc.returncode}: "
            f"{(proc.stderr or proc.stdout).strip()[:300]}"
        )
    if not proc.stdout.strip():
        raise PreflightError(f"{' '.join(args)} printed nothing")
    return proc.stdout


def read_live(path: str | None = None) -> list[dict]:
    """The live crew runs, each field read as the view actually carries it.

    `plan` is present on most rows and null on some, so it is read with get();
    a row that carries neither a plan nor a node cannot be classified and is
    refused rather than skipped. An empty run list is refused too: an idle
    fleet and a probe that answered nothing read the same, and only one of them
    is safe to treat as quiescence.
    """
    if path:
        try:
            text = Path(path).read_text()
        except OSError as exc:
            raise PreflightError(
                f"recorded live view {path} unreadable: {exc}"
            ) from exc
    else:
        text = _call(["reckon", "crew", "view", "live", "--project", "imas-codex"])
    try:
        doc = json.loads(text)
    except json.JSONDecodeError as exc:
        raise PreflightError(f"live view is not JSON: {exc}") from exc
    if not isinstance(doc, dict) or doc.get("ok") is not True:
        raise PreflightError("live view did not report ok")
    runs = doc.get("runs")
    if not isinstance(runs, list) or not runs:
        raise PreflightError(
            "live view returned no runs: an empty reading cannot "
            "be told from a failed probe"
        )
    rows = []
    for index, row in enumerate(runs):
        if not isinstance(row, dict):
            raise PreflightError(f"live row {index} is not an object")
        missing = [k for k in ("run_id", "phase", "classification") if k not in row]
        if missing:
            raise PreflightError(f"live row {index} lacks {missing}")
        plan = row.get("plan")
        node = row.get("node")
        if not plan and not node:
            raise PreflightError(
                f"live row {index} ({row['run_id']}) carries neither plan nor node"
            )
        rows.append(
            {
                "run_id": row["run_id"],
                "plan": plan or "",
                "node": node or "",
                "role": row.get("role") or "",
                "phase": row["phase"],
                "classification": row["classification"],
            }
        )
    return rows


def read_graph_changes() -> int:
    """Standard-name change rows written in the last ten minutes.

    The ledger stamps its rows with `changed_at`; reading `created_at`, a
    property the node does not carry, compares against null and returns zero
    rows however busy the graph is, which reads exactly like quiescence.
    """
    gc = GraphClient()
    rows = gc.query(
        "MATCH (c:StandardNameChange) "
        "WHERE c.changed_at > datetime() - duration({minutes: 10}) "
        "RETURN count(*) AS n"
    )
    if not rows or rows[0].get("n") is None:
        raise PreflightError("the change-row count came back without a value")
    return int(rows[0]["n"])


def read_queue() -> list[str]:
    """The scheduler queue, where an empty list is a real answer, not a failure."""
    text = _call(["squeue", "-u", "mcintos", "-h", "-o", "%i %j %T"])
    return [line for line in text.splitlines() if line.strip()]


# Phases in which a run holds no turn and cannot write. Anything else — a phase
# this list does not name included — is treated as capable, so an unrecognised
# phase refuses rather than passes.
SETTLED_PHASES = (
    "complete",
    "failed",
    "blocked",
    "blocked-upstream",
    "awaiting-upstream",
    "queued",
    "paused",
    "abandoned",
    "discarded",
    "superseded",
)


def is_live_writer(row: dict) -> bool:
    if (row.get("role") or "") in READ_ONLY_ROLES:
        return False
    if (row.get("phase") or "") in SETTLED_PHASES:
        return False
    haystack = f"{row.get('plan') or ''} {row.get('node') or ''}"
    return any(plan in haystack for plan in WRITER_PLANS)


def decide(readings: dict, self_run: str = RUN) -> dict:
    """Judge the readings. Every unknown is a refusal, never a pass."""
    refusals = []
    changes = readings.get("graph_changes_last_10m")
    if changes is None:
        refusals.append({"check": "graph changes", "reason": "no reading"})
    elif changes:
        refusals.append(
            {
                "check": "graph changes",
                "reason": f"{changes} standard-name change rows in the last 10 minutes",
            }
        )
    runs = readings.get("live_crew_runs") or []
    if not runs:
        refusals.append({"check": "live crew runs", "reason": "no reading"})
    for row in runs:
        if row.get("run_id") == self_run:
            continue
        if is_live_writer(row):
            refusals.append(
                {
                    "check": "live crew runs",
                    "reason": f"{row['run_id']} is a live standard-name writer "
                    f"(plan {row.get('plan') or '-'}, node {row.get('node') or '-'}, "
                    f"role {row.get('role') or '-'}, phase {row.get('phase')})",
                }
            )
    for line in readings.get("queue") or []:
        name = line.split()[1] if len(line.split()) > 1 else ""
        if any(plan in name for plan in WRITER_PLANS):
            refusals.append(
                {"check": "queue", "reason": f"queued or running: {line.strip()}"}
            )
    return {
        "ok": not refusals,
        "self_run": self_run,
        "checked_at": datetime.now(UTC).isoformat(),
        "readings": readings,
        "refusals": refusals,
    }


def preflight(live_json: str | None = None) -> dict:
    """Collect every reading, then judge it. An unreadable probe raises."""
    readings = {
        "graph_changes_last_10m": read_graph_changes(),
        "live_crew_runs": read_live(live_json),
        "queue": read_queue(),
    }
    return decide(readings)


def verify(gc: GraphClient, old: str, into: str) -> dict:
    row = gc.query(
        "MATCH (old:StandardName {id:$old}), (sn:StandardName {id:$into}) "
        "OPTIONAL MATCH (src:StandardNameSource {source_type:'dd'})"
        "-[:PRODUCED_NAME]->(sn) "
        "WHERE src.status <> 'stale' "
        "OPTIONAL MATCH (old)-[r:REFINED_FROM]->(sn) "
        "RETURN old.name_stage AS old_stage, old.status AS old_status, "
        "sn.name_stage AS target_stage, "
        "collect(DISTINCT src.source_id) AS target_sources, "
        "count(DISTINCT r) AS lineage",
        old=old,
        into=into,
    )
    if not row:
        return {}
    facts = dict(row[0])
    moving = gc.query(
        "MATCH (src:StandardNameSource {source_type:'dd', status:'live'})"
        "-[:PRODUCED_NAME]->(old:StandardName {id:$old}) "
        "RETURN count(src) AS live_sources_still_on_old",
        old=old,
    )
    facts["live_sources_still_on_old"] = (
        moving[0]["live_sources_still_on_old"] if moving else None
    )
    return facts


def main() -> None:
    reading = json.loads((DATA / "folds-reading.json").read_text())
    folds = [row for row in reading["pairs"] if row["decision"] == "fold"]
    print(f"folds to apply: {len(folds)}", flush=True)
    try:
        checks = preflight()
    except PreflightError as exc:
        print(f"preflight could not read a probe, refusing: {exc}", flush=True)
        raise SystemExit(1) from exc
    print("preflight:", json.dumps(checks), flush=True)
    if not checks["ok"]:
        print(
            "preflight refused the write:", json.dumps(checks["refusals"]), flush=True
        )
        raise SystemExit(1)
    if not APPLY:
        print("dry run only; pass --apply to write", flush=True)

    applied = []
    prior: dict[tuple[str, str], dict] = {}
    if "--resume" in sys.argv:
        earlier = json.loads((DATA / "folds-applied.json").read_text())
        for entry in earlier.get("pairs") or []:
            prior[(entry["old"], entry["into"])] = entry
        applied = list(prior.values())
        print(f"resumed with {len(applied)} recorded pairs", flush=True)

    def flush() -> None:
        (DATA / "folds-applied.json").write_text(
            json.dumps(
                {"preflight": checks, "apply": APPLY, "pairs": applied}, indent=1
            )
        )

    gc = GraphClient()
    for index, row in enumerate(folds, 1):
        old, into = row["old"], row["into"]
        if (old, into) in prior:
            print(f"{index}/{len(folds)} recorded {old} -> {into}", flush=True)
            continue
        try:
            dry = supersede_into(old, into, dry_run=True)
        except Exception as exc:
            applied.append(
                {
                    "old": old,
                    "into": into,
                    "stratum": row["stratum"],
                    "outcome": "error-dry-run",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            flush()
            print(f"{index}/{len(folds)} DRY ERROR {old} -> {into}: {exc}", flush=True)
            continue
        entry = {"old": old, "into": into, "stratum": row["stratum"], "dry_run": dry}
        if not dry.get("ok"):
            entry["outcome"] = "refused-dry-run"
            applied.append(entry)
            flush()
            print(
                f"{index}/{len(folds)} dried refusal {old} -> {into}: {dry.get('reason')}",
                flush=True,
            )
            continue
        if not APPLY:
            entry["outcome"] = "dry-run-ok"
            applied.append(entry)
            continue
        try:
            result = supersede_into(old, into, dry_run=False)
        except Exception as exc:
            entry["outcome"] = "error-write"
            entry["error"] = f"{type(exc).__name__}: {exc}"
            applied.append(entry)
            flush()
            print(
                f"{index}/{len(folds)} WRITE ERROR {old} -> {into}: {exc}", flush=True
            )
            continue
        entry["write"] = result
        if result.get("ok"):
            entry["outcome"] = (
                "already-superseded" if result.get("already_superseded") else "folded"
            )
            try:
                entry["verified"] = verify(gc, old, into)
            except Exception as exc:
                entry["verified"] = {"error": f"{type(exc).__name__}: {exc}"}
        else:
            entry["outcome"] = "refused-write"
        applied.append(entry)
        flush()
        print(f"{index}/{len(folds)} {entry['outcome']} {old} -> {into}", flush=True)

    flush()
    counts: dict[str, int] = {}
    for entry in applied:
        counts[entry["outcome"]] = counts.get(entry["outcome"], 0) + 1
    print("outcomes", counts, flush=True)


if __name__ == "__main__":
    main()
