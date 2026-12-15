"""Read back, from the graph's own change records, who else wrote standard names
while this run folded, and whether any other writer overlapped.

The preflight that guarded the folds failed open, so this is the after-the-fact
reading it should have made. Two windows are audited: the fold writes, and the
later reversal attempts (which wrote nothing but are checked the same way).

Every StandardNameChange row in each window is listed with its origin and
operation, classified as this run's own fold or another writer's. Run records
under the crew live store are read for the runs that were live across each
window, with their plan and the last time their stream was written, because a
run can be live and still be writing nothing.

Usage: python audit-writers-window.py
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

REPO = "/home/ITER/mcintos/Code/imas-codex"
sys.path.insert(0, REPO)

from iter_codex.graph.client import GraphClient  # noqa: E402

WORK = Path(__file__).resolve().parent
RUN = "r-20261208T000657585479-names-follow-the-rules-s12"
LIVE = Path("/home/ITER/mcintos/.config/reckon/crew/live")
FOLD_ORIGIN = "catalog_edit"
FOLD_OP = "fold_identity"
# Plans whose nodes write standard names; a live run of one of these is a writer
# regardless of which command it happens to be running at this instant.
WRITER_PLANS = ("names-follow-the-rules", "sn-full-dd-continuation")

OUR_FOLDS = (
    "MATCH (c:StandardNameChange) "
    "WHERE c.id IN $ids "
    "RETURN c.id AS id, c.from_name AS retired, c.to_name AS kept, "
    "c.changed_at AS at ORDER BY c.changed_at"
)


def our_change_ids() -> list[str]:
    """The change rows this run's own writes created, read from its apply record.

    The ledger's own run_id field carries the sanctioned path's fold id
    (`sn-fold:<uuid>`), not the crew run that drove it, so the identity of our
    rows comes from the record of what was written, not from the ledger.
    """
    doc = json.loads((WORK / "folds-applied.json").read_text())
    ids = []
    for pair in doc.get("pairs") or []:
        write = pair.get("write") or {}
        if write.get("dry_run"):
            continue
        if pair.get("outcome") not in ("folded", "already-superseded"):
            continue
        change = write.get("change_id")
        if not change:
            raise SystemExit(
                f"applied pair {pair.get('old')} records no change_id: cannot audit it"
            )
        ids.append(change)
    if not ids:
        raise SystemExit("no applied change ids in folds-applied.json")
    return ids


WINDOW = (
    "MATCH (c:StandardNameChange) "
    "WHERE c.changed_at >= datetime($t0) AND c.changed_at <= datetime($t1) "
    "RETURN c.id AS id, c.origin AS origin, c.operation AS operation, "
    "c.from_name AS retired, c.to_name AS kept, c.changed_at AS at, "
    "c.reason AS reason ORDER BY c.changed_at"
)
ORIGIN_SPAN = (
    "MATCH (c:StandardNameChange) "
    "WHERE c.changed_at >= datetime($t0) AND c.changed_at <= datetime($t1) "
    "RETURN c.origin AS origin, c.operation AS operation, count(*) AS n, "
    "min(c.changed_at) AS first, max(c.changed_at) AS last ORDER BY n DESC"
)
NEAREST_BEFORE = (
    "MATCH (c:StandardNameChange) WHERE c.changed_at < datetime($t) "
    "AND NOT (c.origin = $origin AND c.operation = $operation) "
    "RETURN c.id AS id, c.origin AS origin, c.operation AS operation, "
    "c.changed_at AS at ORDER BY c.changed_at DESC LIMIT $n"
)
NEAREST_AFTER = (
    "MATCH (c:StandardNameChange) WHERE c.changed_at > datetime($t) "
    "AND NOT (c.origin = $origin AND c.operation = $operation) "
    "RETURN c.id AS id, c.origin AS origin, c.operation AS operation, "
    "c.changed_at AS at ORDER BY c.changed_at LIMIT $n"
)


def run_of(reason: str | None) -> str:
    try:
        doc = json.loads(reason or "")
    except Exception:
        return ""
    return str(doc.get("run_id") or doc.get("run") or "")


def dt(value) -> datetime:
    if isinstance(value, datetime):
        return value
    return datetime.fromisoformat(str(value).replace("Z", "+00:00"))


def windows() -> tuple[dict[str, tuple[datetime, datetime]], dict]:
    gc = GraphClient()
    ids = our_change_ids()
    folds = gc.query(OUR_FOLDS, ids=ids)
    if not folds:
        raise SystemExit(
            "no fold rows found for this run: cannot locate the fold window"
        )
    if len(folds) != len(ids):
        raise SystemExit(
            f"{len(ids)} change ids recorded, {len(folds)} found in the graph"
        )
    first, last = dt(folds[0]["at"]), dt(folds[-1]["at"])
    attempts = sorted((WORK / "revert-dry-runs").glob("*.log"))
    if not attempts:
        raise SystemExit("no dry-run logs: cannot locate the attempt window")
    stamps = sorted(p.stat().st_mtime for p in attempts)
    a0 = datetime.fromtimestamp(stamps[0], UTC)
    a1 = datetime.fromtimestamp(stamps[-1], UTC)
    ten = timedelta(minutes=10)
    return (
        {
            "fold": (first - ten, last + ten),
            "attempt": (a0 - ten, a1 + ten),
        },
        {
            "fold_writes": {"first": first, "last": last, "rows": len(folds)},
            "attempt_dry_runs": {"first": a0, "last": a1, "logs": len(attempts)},
        },
        set(ids),
    )


def stream_files(run_dir: Path) -> list[dict]:
    """Every stream a run has written, with the last moment it wrote to it.

    A resumed attempt appends to resume-<n>.jsonl rather than to stream.jsonl,
    so reading only the first stream would date a live resumed run to its
    original attempt. Each file is listed so a reader can see where the run was
    quiet and where it was not, rather than only the newest stamp.
    """
    out = []
    for name in ["stream.jsonl", *[f"resume-{n}.jsonl" for n in range(1, 9)]]:
        path = run_dir / name
        if path.exists():
            out.append(
                {
                    "file": name,
                    "size": path.stat().st_size,
                    "last_written": datetime.fromtimestamp(
                        path.stat().st_mtime, UTC
                    ).isoformat(),
                }
            )
    return out


def live_rows(t0: datetime, t1: datetime) -> list[dict]:
    out = []
    for path in sorted(LIVE.glob("*.json")):
        try:
            doc = json.loads(path.read_text())
        except Exception as exc:
            out.append({"record": path.name, "error": f"unreadable record: {exc}"})
            continue
        if doc.get("project") != "imas-codex":
            continue
        run_id = doc.get("run_id") or path.stem
        node = doc.get("node") or {}
        plan = node.get("plan") if isinstance(node, dict) else None
        row = {
            "run_id": run_id,
            "plan": plan,
            "role": node.get("role") if isinstance(node, dict) else None,
            "phase": doc.get("phase"),
            "created_at": doc.get("created_at"),
            "launched_at": doc.get("launched_at"),
            "stream_last_written": None,
        }
        # A run is live from the earliest record of it to the last byte it wrote,
        # so the start is the earlier of created_at and launched_at: a resumed
        # run's launched_at is its resume, which would hide the first attempt.
        starts = []
        for key in ("created_at", "launched_at"):
            if doc.get(key):
                try:
                    starts.append(dt(doc[key]))
                except Exception as exc:
                    row["error"] = f"{key} unreadable: {exc}"
        if not starts:
            row["error"] = "record carries neither created_at nor launched_at"
            out.append(row)
            continue
        start = min(starts)
        run_dir = Path("/home/ITER/mcintos/.config/reckon/crew/runs") / str(run_id)
        streams = stream_files(run_dir)
        row["streams"] = streams
        stamps = [dt(s["last_written"]) for s in streams]
        row["stream_last_written"] = max(stamps).isoformat() if stamps else None
        end = max([start, *stamps])
        if start <= t1 and end >= t0:
            out.append(row)
    return out


def audit_window(
    gc: GraphClient, name: str, t0: datetime, t1: datetime, own_ids: set[str]
) -> dict:
    rows = gc.query(WINDOW, t0=t0.isoformat(), t1=t1.isoformat())
    ours, others = [], []
    for row in rows:
        rec = {
            "id": row["id"],
            "origin": row["origin"],
            "operation": row["operation"],
            "retired": row["retired"],
            "kept": row["kept"],
            "at": str(row["at"]),
            "run": run_of(row.get("reason")),
        }
        (ours if rec["id"] in own_ids else others).append(rec)
    before = gc.query(
        NEAREST_BEFORE, t=t0.isoformat(), origin=FOLD_ORIGIN, operation=FOLD_OP, n=3
    )
    after = gc.query(
        NEAREST_AFTER, t=t1.isoformat(), origin=FOLD_ORIGIN, operation=FOLD_OP, n=3
    )
    runs = live_rows(t0, t1)
    foreign = [r for r in runs if r.get("run_id") != RUN]
    writer_runs = [r for r in foreign if (r.get("plan") or "") in WRITER_PLANS]
    definitions = [
        r
        for r in others
        if r["operation"]
        not in (
            "pool_admission_returned",
            "pool_exhausted",
            "provider_refusal",
            "provider_receipt",
        )
    ]
    own_names = {n for r in ours for n in (r["retired"], r["kept"]) if n}
    other_names = {n for r in others for n in (r["retired"], r["kept"]) if n}
    return {
        "shared_names": sorted(own_names & other_names),
        "own_names": len(own_names),
        "other_names": len(other_names),
        "window": name,
        "from": t0.isoformat(),
        "to": t1.isoformat(),
        "rows_total": len(rows),
        "own_rows": len(ours),
        "other_writer_rows": others,
        "other_writer_count": len(others),
        "other_writer_definition_rows": definitions,
        "other_writer_definition_count": len(definitions),
        "live_standard_name_runs": writer_runs,
        "nearest_other_before": [
            {
                "id": r["id"],
                "origin": r["origin"],
                "operation": r["operation"],
                "at": str(r["at"]),
            }
            for r in before
        ],
        "nearest_other_after": [
            {
                "id": r["id"],
                "origin": r["origin"],
                "operation": r["operation"],
                "at": str(r["at"]),
            }
            for r in after
        ],
        "overlapping_run_records": live_rows(t0, t1),
    }


def summarise(report: dict) -> dict:
    """The audit's findings without the per-row listings, small enough to commit.

    The page renders its numbers from this file, so a reader can check every
    figure in the prose against the reading that produced it.
    """
    windows = []
    for win in report["windows"]:
        operations = {}
        for row in win["other_writer_rows"]:
            key = f"{row['origin']}/{row['operation']}"
            operations.setdefault(key, {"n": 0, "first": row["at"], "last": row["at"]})
            operations[key]["n"] += 1
            operations[key]["last"] = row["at"]
        windows.append(
            {
                "window": win["window"],
                "from": win["from"],
                "to": win["to"],
                "rows_total": win["rows_total"],
                "own_rows": win["own_rows"],
                "own_names": win["own_names"],
                "other_writer_count": win["other_writer_count"],
                "other_writer_definition_count": win["other_writer_definition_count"],
                "other_names": win["other_names"],
                "shared_names": win["shared_names"],
                "other_operations": operations,
                "nearest_other_before": win["nearest_other_before"][:1],
                "nearest_other_after": win["nearest_other_after"][:1],
                "live_standard_name_runs": [
                    {
                        "run_id": r.get("run_id"),
                        "plan": r.get("plan"),
                        "phase": r.get("phase"),
                        "created_at": r.get("created_at"),
                        "launched_at": r.get("launched_at"),
                        "streams": r.get("streams"),
                    }
                    for r in win["live_standard_name_runs"]
                ],
                "overlapping_run_records": len(win["overlapping_run_records"]),
            }
        )
    return {
        "run": report["run"],
        "anchors": report["anchors"],
        "windows": windows,
        "origin_span_between_windows": report["origin_span_between_windows"],
    }


def main() -> None:
    gc = GraphClient()
    bounds, anchors, own_ids = windows()
    span = gc.query(
        ORIGIN_SPAN,
        t0=min(b[0] for b in bounds.values()).isoformat(),
        t1=max(b[1] for b in bounds.values()).isoformat(),
    )
    report = {
        "run": RUN,
        "anchors": {
            k: {kk: str(vv) for kk, vv in v.items()} for k, v in anchors.items()
        },
        "windows": [audit_window(gc, name, *bounds[name], own_ids) for name in bounds],
        "origin_span_between_windows": [
            {
                "origin": r["origin"],
                "operation": r["operation"],
                "n": r["n"],
                "first": str(r["first"]),
                "last": str(r["last"]),
            }
            for r in span
        ],
    }
    out = WORK / "writers-window-audit.json"
    out.write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps(report, indent=1, default=str))
    print(f"written {out}")
    compact = summarise(report)
    small = WORK / "writers-window-audit-summary.json"
    small.write_text(json.dumps(compact, indent=1))
    print(json.dumps(compact, indent=1))
    print(f"written {small}")


if __name__ == "__main__":
    main()
