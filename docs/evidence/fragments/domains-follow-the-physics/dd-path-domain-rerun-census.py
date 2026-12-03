"""Read back the path-domain rerun and compare it with the pre-write snapshot.

``--snapshot`` records every IMASNode path's domain state, which is both the
restore source for this change and the "before" side of the comparison.
``--census`` reads the live graph after the rerun and reports:

* the rerun set the build reads (removed value, no recorded mechanism, union,
  and the overlap between them);
* per-domain path counts, before and after, side by side;
* the mechanism census over domain-bearing paths;
* every path whose domain or mechanism changed, with the rerun marker;
* every path outside the rerun set whose domain or mechanism changed, which is
  a narrowing violation and must be empty;
* a sample of moved paths drawn by a recorded seed.

Both outputs are JSON; ``--html`` renders the same numbers in one page.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

from iter_codex.definitions.physics import load_isn_physics_domains
from iter_codex.graph.client import GraphClient

SAMPLE_SEED = 20261202
SAMPLE_SIZE = 24

STATE_QUERY = """
MATCH (n:IMASNode)
RETURN n.id AS id,
       n.ids AS ids,
       n.physics_domain AS domain,
       n.domain_source AS source,
       toString(n.domain_classified_at) AS classified_at,
       toString(n.domain_rerun_at) AS rerun_at
"""


def _state(gc: GraphClient) -> dict[str, dict[str, Any]]:
    return {row["id"]: row for row in gc.query(STATE_QUERY)}


def _write_snapshot(gc: GraphClient, path: Path) -> dict[str, Any]:
    state = _state(gc)
    payload = {
        "captured_at": None,
        "paths": [state[pid] for pid in sorted(state)],
    }
    from datetime import UTC, datetime

    payload["captured_at"] = datetime.now(UTC).isoformat()
    path.write_text(json.dumps(payload, indent=0, sort_keys=True))
    return {"path_count": len(state), "path": str(path)}


def _mechanism_census(rows: dict[str, dict[str, Any]]) -> dict[str, int]:
    census: Counter[str] = Counter()
    for row in rows.values():
        if row["domain"] is not None:
            census[row["source"] or "<null>"] += 1
    return dict(sorted(census.items()))


def _domain_counts(rows: dict[str, dict[str, Any]], ruled: set[str]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for row in rows.values():
        if row["domain"] is not None:
            counts[row["domain"]] += 1
    return {d: counts.get(d, 0) for d in sorted(set(counts) | ruled)}


def _rerun_set(rows: dict[str, dict[str, Any]], ruled: set[str]) -> set[str]:
    return {
        pid
        for pid, row in rows.items()
        if row["domain"] is not None
        and (row["source"] is None or row["domain"] not in ruled)
    }


def _census(
    before: dict[str, dict[str, Any]],
    after: dict[str, dict[str, Any]],
    ruled: set[str],
) -> dict[str, Any]:
    rerun = _rerun_set(before, ruled)
    removed = {
        pid
        for pid, row in before.items()
        if row["domain"] not in ruled and row["domain"] is not None
    }
    unrecorded = {
        pid
        for pid, row in before.items()
        if row["domain"] is not None and row["source"] is None
    }

    moved: list[dict[str, Any]] = []
    violations: list[dict[str, Any]] = []
    for pid in sorted(after):
        old = before.get(pid, {})
        new = after[pid]
        changed = (old.get("domain"), old.get("source")) != (
            new["domain"],
            new["source"],
        )
        if not changed:
            continue
        entry = {
            "id": pid,
            "before": old.get("domain"),
            "before_mechanism": old.get("source"),
            "after": new["domain"],
            "after_mechanism": new["source"],
            "rerun_at": new["rerun_at"],
        }
        if pid in rerun:
            moved.append(entry)
        else:
            violations.append(entry)

    added = sorted(set(after) - set(before))
    removed_paths = sorted(set(before) - set(after))

    sample = random.Random(SAMPLE_SEED).sample(moved, min(SAMPLE_SIZE, len(moved)))

    before_counts = _domain_counts(before, ruled)
    after_counts = _domain_counts(after, ruled)

    return {
        "paths_before": len(before),
        "paths_after": len(after),
        "paths_added": added,
        "paths_removed": removed_paths,
        "ruled_vocabulary": sorted(ruled),
        "rerun_set": {
            "size": len(rerun),
            "removed_value": len(removed),
            "no_mechanism": len(unrecorded),
            "both": len(removed & unrecorded),
        },
        "still_removed_value": sorted(
            pid
            for pid, row in after.items()
            if row["domain"] not in ruled and row["domain"] is not None
        ),
        "still_without_mechanism": sorted(
            pid
            for pid, row in after.items()
            if row["domain"] is not None and row["source"] is None
        ),
        "domain_counts_before": before_counts,
        "domain_counts_after": after_counts,
        "mechanism_before": _mechanism_census(before),
        "mechanism_after": _mechanism_census(after),
        "moved": moved,
        "moved_count": len(moved),
        "marked_in_rerun_set": len(
            rerun & {pid for pid, row in after.items() if row["rerun_at"]}
        ),
        "outside_set_changes": violations,
        "sample": sample,
        "sample_seed": SAMPLE_SEED,
        "sample_size": len(sample),
    }


def _html(result: dict[str, Any], digest: str) -> str:
    def rows(mapping: dict[str, int]) -> str:
        return "".join(
            f"<tr><td>{key}</td><td class='n'>{value}</td></tr>"
            for key, value in sorted(mapping.items())
        )

    domains = "".join(
        f"<tr><td>{d}</td><td class='n'>{result['domain_counts_before'].get(d, 0)}</td>"
        f"<td class='n'>{result['domain_counts_after'].get(d, 0)}</td></tr>"
        for d in sorted(
            set(result["domain_counts_before"]) | set(result["domain_counts_after"])
        )
    )
    sample = "".join(
        f"<tr><td class='path'>{row['id']}</td><td>{row['before']}</td>"
        f"<td>{row['before_mechanism']}</td><td>{row['after']}</td>"
        f"<td>{row['after_mechanism']}</td><td class='path'>{row['rerun_at']}</td></tr>"
        for row in result["sample"]
    )
    rerun = result["rerun_set"]
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>Path domain rerun census</title>
<style>
body{{font:15px/1.5 -apple-system,Segoe UI,Roboto,sans-serif;max-width:72rem;margin:2rem auto;padding:0 1rem;color:#1b1f24}}
h1{{font-size:1.5rem}} h2{{font-size:1.15rem;margin-top:2rem}}
table{{border-collapse:collapse;width:100%;margin:.5rem 0}}
th,td{{text-align:left;padding:.25rem .5rem;border-bottom:1px solid #e5e7eb}}
td.n{{text-align:right;font-variant-numeric:tabular-nums}}
td.path{{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:.85em}}
.verdict{{font-weight:600}} .ok{{color:#146c43}} .bad{{color:#b42318}}
</style></head><body>
<h1>Path domain rerun census</h1>
<p>Snapshot digest <code>{digest}</code>. Seed {result["sample_seed"]}.
Paths before {result["paths_before"]}, after {result["paths_after"]}.</p>
<h2>Provenance</h2>
<table>
<tr><td>command</td><td class="path">{
        result.get("command") or "none recorded"
    }</td></tr>
<tr><td>apply log</td><td class="path">{
        result.get("apply_log") or "none recorded"
    }</td></tr>
<tr><td>planted control log</td><td class="path">{
        result.get("control_log") or "none recorded"
    }</td></tr>
<tr><td>snapshot</td><td class="path">{result.get("snapshot") or ""}</td></tr>
</table>
<h2>Rerun set</h2>
<table><tr><th>measure</th><th>paths</th></tr>
{
        rows(
            {
                "rerun set": rerun["size"],
                "carrying a removed value": rerun["removed_value"],
                "carrying no recorded mechanism": rerun["no_mechanism"],
                "in both": rerun["both"],
            }
        )
    }
</table>
<h2>Ruled vocabulary after the rerun</h2>
<table><tr><th>domain</th><th>before</th><th>after</th></tr>{domains}</table>
<h2>Mechanism census</h2>
<table><tr><th>mechanism</th><th>before</th><th>after</th></tr>
{
        "".join(
            f"<tr><td>{k}</td><td class='n'>{v}</td><td class='n'>{result['mechanism_after'].get(k, 0)}</td></tr>"
            for k, v in sorted(result["mechanism_before"].items())
        )
    }
</table>
<h2>Verdicts</h2>
<table>
<tr><td>paths still carrying a removed value</td><td class='n'>{
        len(result["still_removed_value"])
    }</td></tr>
<tr><td>paths still without a recorded mechanism</td><td class='n'>{
        len(result["still_without_mechanism"])
    }</td></tr>
<tr><td>moved paths</td><td class='n'>{result["moved_count"]}</td></tr>
<tr><td>moved paths carrying the rerun marker</td><td class='n'>{
        result["marked_in_rerun_set"]
    }</td></tr>
<tr><td>paths outside the set that changed</td><td class='n'>{
        len(result["outside_set_changes"])
    }</td></tr>
</table>
<h2>Sample for hand reading (first {len(result["sample"])} moved paths by seed)</h2>
<table><tr><th>path</th><th>before</th><th>before mechanism</th><th>after</th><th>after mechanism</th><th>rerun at</th></tr>{
        sample
    }</table>
</body></html>
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--census", action="store_true")
    parser.add_argument("--before", type=Path)
    parser.add_argument("--json", type=Path)
    parser.add_argument(
        "--full-json",
        type=Path,
        help="Write the whole census, including every moved path, to a run file.",
    )
    parser.add_argument("--html", type=Path)
    parser.add_argument("--command", help="The command that produced the graph state.")
    parser.add_argument("--apply-log", type=Path)
    parser.add_argument("--control-log", type=Path)
    args = parser.parse_args()

    gc = GraphClient()
    ruled = set(load_isn_physics_domains())

    if args.snapshot:
        print(json.dumps(_write_snapshot(gc, args.snapshot)))
        return
    if not args.census:
        parser.error("give --snapshot or --census")
    if args.before is None:
        parser.error("--census needs --before")

    before_payload = json.loads(args.before.read_text())
    before = {row["id"]: row for row in before_payload["paths"]}
    after = _state(gc)
    digest = hashlib.sha256(args.before.read_bytes()).hexdigest()

    result = _census(before, after, ruled)
    result["snapshot"] = str(args.before)
    result["snapshot_sha256"] = digest
    result["snapshot_captured_at"] = before_payload["captured_at"]
    result["command"] = args.command
    result["apply_log"] = str(args.apply_log) if args.apply_log else None
    result["control_log"] = str(args.control_log) if args.control_log else None
    if args.full_json:
        args.full_json.write_text(json.dumps(result, indent=2, sort_keys=True))
    if args.json:
        committed = dict(result)
        committed.pop("moved")
        committed["moved_entries"] = (
            f"omitted: {result['moved_count']} entries; the full list is the "
            f"run file {args.full_json}"
            if args.full_json
            else "omitted"
        )
        args.json.write_text(json.dumps(committed, indent=2, sort_keys=True))
    if args.html:
        args.html.write_text(_html(result, digest))
    print(
        json.dumps(
            {
                "rerun_set": result["rerun_set"],
                "moved": result["moved_count"],
                "still_removed_value": len(result["still_removed_value"]),
                "still_without_mechanism": len(result["still_without_mechanism"]),
                "outside_set_changes": len(result["outside_set_changes"]),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
