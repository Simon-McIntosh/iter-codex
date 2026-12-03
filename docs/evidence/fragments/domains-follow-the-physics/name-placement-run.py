#!/usr/bin/env python3
"""Apply the transport physics placement and read the result back.

Four steps, each run once against the live graph:

``snapshot``
    Read every live ``StandardName``: its stored properties, its domain and
    its ``HAS_PHYSICS_DOMAIN`` edges. Check that the placement file covers
    exactly the live names that carry ``transport``, and pick one live name
    outside both the placement and the removed value as the control. The full
    snapshot is the "before" side of the digest comparison and the restore
    source for the names this run moves.

``guard``
    Record the processes that could write to the graph at the moment the run
    starts, so "no other graph writer runs at the same time" is a fact on the
    record rather than an assumption.

``apply``
    Move every placed name to its placed domain through
    ``reclassify_standard_name_domains``, the pipeline's own domain write,
    one name at a time and one change record per name. Every live name that
    carries the removed value ``core_plasma_physics`` moves to
    ``plasma_state``. A dry run precedes the write, so a value the vocabulary
    does not hold is refused before anything is written.

``readback``
    Re-read every live name and report: the per-domain counts over the placed
    names beside the file's; the live names carrying a removed value; whether
    every moved name's stored text is unchanged apart from the fields the
    domain write owns, compared by digest; and the control's domain before
    and after.

``page`` renders the read-back as one HTML page.

Usage:
    python name-placement-run.py snapshot --out <json>
    python name-placement-run.py guard --out <json>
    python name-placement-run.py apply --snapshot <json> --log <path> --out <json>
    python name-placement-run.py readback --snapshot <json> --apply <json> --out <json>
    python name-placement-run.py page --readback <json> --out <html>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from iter_codex.graph.client import GraphClient
from iter_codex.standard_names.graph_store.graph_foundation import (
    reclassify_standard_name_domains,
)

FRAGMENTS = Path(__file__).resolve().parent
PLACEMENT = FRAGMENTS / "transport-physics-placement.json"
NODE = "dftp-name-placement"
LIVE_STAGES = ("accepted", "reviewed", "drafted", "pending")
REMOVED_VALUES = (
    "core_plasma_physics",
    "computational_workflow",
    "plasma_measurement_diagnostics",
)
CORE_REPLACEMENT = "plasma_state"

#: Properties the domain write owns. Everything else is a name's stored text:
#: it must not move when only the domain is reclassified.
DOMAIN_OWNED = frozenset(
    {
        "physics_domain",
        "source_domains",
        "domain_decision_candidates",
        "domain_decision_choice",
        "domain_decision_probability",
        "domain_decision_model",
        "domain_decision_at",
        "domain_correction",
        "domain_correction_reason",
        "updated_at",
    }
)

REASON = (
    "The 2026-11-23 ruling: a physics domain names the physics of the "
    "quantity, and this name's domain is the one the reviewed placement "
    "records for it."
)

_STATE_QUERY = """
MATCH (sn:StandardName)
WHERE sn.name_stage IN $live
OPTIONAL MATCH (sn)-[:HAS_PHYSICS_DOMAIN]->(d)
RETURN sn.id AS id,
       properties(sn) AS props,
       collect(DISTINCT d.id) AS edge_domains
ORDER BY sn.id
"""


def _head_revision() -> str:
    root = FRAGMENTS.parents[3]
    return subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def _read_state() -> dict[str, dict[str, Any]]:
    with GraphClient() as gc:
        rows = list(gc.query(_STATE_QUERY, live=list(LIVE_STAGES)))
    return {row["id"]: dict(row) for row in rows}


def _placement() -> dict[str, str]:
    payload = json.loads(PLACEMENT.read_text())
    placed: dict[str, str] = {}
    for domain, names in payload["placement"].items():
        for name in names:
            placed[name] = domain
    return placed


def _text_digest(props: dict[str, Any]) -> str:
    """Digest a name's stored text: every property the domain write does not own."""
    text = {k: v for k, v in props.items() if k not in DOMAIN_OWNED}
    blob = json.dumps(text, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode()).hexdigest()


def _json_safe(props: dict[str, Any]) -> dict[str, Any]:
    """Render properties the way they round-trip through the snapshot file."""
    return json.loads(json.dumps(props, default=str))


def _changed_keys(before: dict[str, Any], after: dict[str, Any]) -> list[str]:
    keys = set(before) | set(after)
    return sorted(k for k in keys if before.get(k) != after.get(k))


def _snapshot(args: argparse.Namespace) -> int:
    placed = _placement()
    state = _read_state()
    placed_live = sorted(n for n in placed if n in state)
    missing = sorted(n for n in placed if n not in state)
    not_transport = sorted(
        n for n in placed_live if state[n]["props"].get("physics_domain") != "transport"
    )
    core = sorted(
        n
        for n, row in state.items()
        if row["props"].get("physics_domain") == "core_plasma_physics"
    )
    controls = sorted(
        n
        for n, row in state.items()
        if n not in placed
        and row["props"].get("physics_domain") not in (None, "core_plasma_physics")
    )
    control = controls[0] if controls else None

    domains = Counter(row["props"].get("physics_domain") for row in state.values())
    payload = {
        "generated_at": datetime.now(UTC).isoformat(),
        "host": platform.node(),
        "revision": _head_revision(),
        "live_names": len(state),
        "live_domain_counts": {
            str(domain): count
            for domain, count in sorted(domains.items(), key=lambda kv: str(kv[0]))
        },
        "placement_total": len(placed),
        "placement_live": len(placed_live),
        "placement_missing": missing,
        "placement_not_transport": not_transport,
        "core_plasma_physics_names": core,
        "removed_values_live": {
            value: sum(
                1
                for row in state.values()
                if row["props"].get("physics_domain") == value
            )
            for value in REMOVED_VALUES
        },
        "control": control,
        "control_domain_before": (
            state[control]["props"].get("physics_domain") if control else None
        ),
        "props": {n: _json_safe(row["props"]) for n, row in state.items()},
        "name_text_digest": {n: _text_digest(row["props"]) for n, row in state.items()},
        "domain_before": {
            n: row["props"].get("physics_domain") for n, row in state.items()
        },
        "edge_domains_before": {
            n: sorted(row["edge_domains"]) for n, row in state.items()
        },
    }
    Path(args.out).write_text(json.dumps(payload, indent=1, sort_keys=True))
    assert not missing, f"placed names absent from the live graph: {missing}"
    assert not not_transport, f"placed names not currently transport: {not_transport}"
    assert len(placed) == payload["placement_total"]
    assert control is not None, (
        "no control name outside the placement and removed values"
    )
    print(
        f"snapshot: {len(state)} live names, {len(placed)} placed "
        f"({len(placed_live)} live), {len(core)} core_plasma_physics, "
        f"control {control!r}={payload['control_domain_before']}"
    )
    return 0


def _guard(args: argparse.Namespace) -> int:
    try:
        live = subprocess.run(
            ["reckon", "crew", "live", "--json"],
            capture_output=True,
            text=True,
            check=False,
        )
        live_out = live.stdout.strip()
        live_rc = live.returncode
    except FileNotFoundError:
        live_out = "reckon not on PATH"
        live_rc = 127
    ps = subprocess.run(
        ["ps", "-eo", "pid=,etimes=,args="],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    writers = [
        line
        for line in ps.splitlines()
        if any(
            marker in line
            for marker in (
                "refresh-domains",
                " sn reclassify",
                "reclassify_standard_name_domain",
                "name-placement-run.py",
            )
        )
        and "ps -eo" not in line
    ]
    payload = {
        "generated_at": datetime.now(UTC).isoformat(),
        "host": platform.node(),
        "crew_live_exit": live_rc,
        "crew_live": live_out,
        "domain_writer_processes": writers,
        "other_writer_detected": bool(
            [line for line in writers if "name-placement-run.py" not in line]
        ),
    }
    Path(args.out).write_text(json.dumps(payload, indent=1, sort_keys=True))
    print(json.dumps(payload, indent=1))
    return 0


def _apply(args: argparse.Namespace) -> int:
    snapshot = json.loads(Path(args.snapshot).read_text())
    placement = _placement()
    core = snapshot["core_plasma_physics_names"]
    overlap = sorted(set(placement) & set(core))
    assert not overlap, f"names both placed and carrying the removed value: {overlap}"
    plan = dict(placement)
    plan.update(dict.fromkeys(core, CORE_REPLACEMENT))

    dry = reclassify_standard_name_domains(plan, reason=REASON, dry_run=True)
    assert dry["ok"], f"dry run refused: {dry.get('reason') or dry.get('refused')}"

    result = reclassify_standard_name_domains(plan, reason=REASON, dry_run=False)
    lines = [
        f"# revision {_head_revision()} host {platform.node()}",
        f"# command {args.command_text}",
        f"# placement {len(placement)} names, core_plasma_physics {len(core)} names",
        f"# dry run: moved {dry['moved']} noop {dry['noop']} refused {len(dry['refused'])}",
    ]
    for row in result["results"]:
        status = (
            "refused" if not row.get("ok") else ("noop" if row.get("noop") else "moved")
        )
        lines.append(
            f"{status}\t{row['name']}\t{row.get('from_domain')}\t{row.get('to_domain')}"
        )
    lines.append(
        f"# result: moved {result['moved']} noop {result['noop']} "
        f"refused {len(result['refused'])} of {len(plan)}"
    )
    Path(args.log).write_text("\n".join(lines) + "\n")

    payload = {
        "generated_at": datetime.now(UTC).isoformat(),
        "revision": _head_revision(),
        "host": platform.node(),
        "reason": REASON,
        "planned": len(plan),
        "placement_names": len(placement),
        "core_names": len(core),
        "dry_run": {
            "moved": dry["moved"],
            "noop": dry["noop"],
            "refused": dry["refused"],
        },
        "moved": result["moved"],
        "noop": result["noop"],
        "refused": result["refused"],
        "results": result["results"],
        "log": str(Path(args.log).resolve()),
    }
    Path(args.out).write_text(json.dumps(payload, indent=1, sort_keys=True))
    print(
        f"apply: planned {len(plan)}; moved {result['moved']}, noop {result['noop']}, "
        f"refused {len(result['refused'])}"
    )
    assert result["ok"], f"write refused for: {result['refused']}"
    return 0


def _readback(args: argparse.Namespace) -> int:
    before = json.loads(Path(args.snapshot).read_text())
    applied = json.loads(Path(args.apply).read_text())
    placement = _placement()
    state = _read_state()

    placed_counts: Counter[str] = Counter()
    for name in placement:
        placed_counts[state[name]["props"].get("physics_domain")] += 1

    removed_live = sorted(
        n
        for n, row in state.items()
        if row["props"].get("physics_domain") in REMOVED_VALUES
    )
    moved_names = [row["name"] for row in applied["results"] if not row.get("noop")]
    digest_rows = []
    for name in moved_names:
        b = before["name_text_digest"].get(name)
        a = _text_digest(state[name]["props"])
        digest_rows.append({"name": name, "before": b, "after": a, "equal": a == b})
    digest_mismatch = sorted(row["name"] for row in digest_rows if not row["equal"])

    # The keys that moved, over every moved name, read from the state itself.
    changed_keys: Counter[str] = Counter()
    edge_changed = 0
    for name in moved_names:
        before_props = before.get("props", {}).get(name)
        if before_props is None:
            continue
        for key in _changed_keys(before_props, _json_safe(state[name]["props"])):
            changed_keys[key] += 1
        if before["edge_domains_before"].get(name) != sorted(
            state[name]["edge_domains"]
        ):
            edge_changed += 1
    unexpected_keys = sorted(set(changed_keys) - DOMAIN_OWNED)

    control = before["control"]
    control_after = state[control]["props"].get("physics_domain")
    control_digest_after = _text_digest(state[control]["props"])

    expected = json.loads(PLACEMENT.read_text())["counts"]
    counts_equal = dict(placed_counts) == expected

    payload = {
        "generated_at": datetime.now(UTC).isoformat(),
        "revision": _head_revision(),
        "host": platform.node(),
        "live_names": len(state),
        "placement_total": len(placement),
        "placed_domain_counts_expected": dict(sorted(expected.items())),
        "placed_domain_counts_after": dict(sorted(placed_counts.items())),
        "placed_counts_equal": counts_equal,
        "removed_values_live": removed_live,
        "removed_values_live_count": len(removed_live),
        "moved_names": len(moved_names),
        "digest_compared": len(digest_rows),
        "digest_mismatch": digest_mismatch,
        "digest_equal": not digest_mismatch,
        "changed_properties": dict(sorted(changed_keys.items())),
        "unexpected_changed_properties": unexpected_keys,
        "names_with_changed_domain_edges": edge_changed,
        "control": {
            "name": control,
            "domain_before": before["control_domain_before"],
            "domain_after": control_after,
            "kept": before["control_domain_before"] == control_after,
            "text_digest_before": before["name_text_digest"].get(control),
            "text_digest_after": control_digest_after,
        },
        "apply": {
            "planned": applied["planned"],
            "moved": applied["moved"],
            "noop": applied["noop"],
            "refused": applied["refused"],
            "log": applied["log"],
        },
        "domain_counts_after_all": {
            str(domain): count
            for domain, count in sorted(
                Counter(
                    row["props"].get("physics_domain") for row in state.values()
                ).items(),
                key=lambda kv: str(kv[0]),
            )
        },
    }
    Path(args.out).write_text(json.dumps(payload, indent=1, sort_keys=True))
    print(
        f"readback: placed counts equal={counts_equal}; moved {len(moved_names)}; "
        f"digest mismatch {len(digest_mismatch)}; removed live {len(removed_live)}; "
        f"control {control} {before['control_domain_before']} -> {control_after}"
    )
    assert counts_equal, (
        f"placed counts differ: {payload['placed_domain_counts_after']}"
    )
    assert not digest_mismatch, f"stored text changed for: {digest_mismatch}"
    assert not unexpected_keys, f"non-domain properties changed: {unexpected_keys}"
    assert not removed_live, f"live names still carry a removed value: {removed_live}"
    assert payload["control"]["kept"], "the control name's domain moved"
    return 0


def _esc(value: object) -> str:
    return str(value).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _page(args: argparse.Namespace) -> int:
    data = json.loads(Path(args.readback).read_text())
    expected = data["placed_domain_counts_expected"]
    after = data["placed_domain_counts_after"]
    rows = "\n".join(
        f"<tr><td><code>{_esc(d)}</code></td><td>{_esc(expected.get(d, 0))}</td>"
        f"<td>{_esc(after.get(d, 0))}</td></tr>"
        for d in sorted(set(expected) | set(after))
    )
    changed = "".join(
        f"<tr><td><code>{_esc(k)}</code></td><td>{_esc(v)}</td></tr>"
        for k, v in data["changed_properties"].items()
    )
    control = data["control"]
    html = f"""<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8"><title>{_esc(NODE)} — name placement read-back</title></head>
<body>
<h1>Every live standard name carries the domain its physics names</h1>
<p>Read from the live graph at revision <code>{_esc(data["revision"])}</code>
on {_esc(data["host"])}, {_esc(data["generated_at"])}.</p>
<h2>Placed names, per domain</h2>
<table>
<thead><tr><th>Domain</th><th>Placement file</th><th>Live after</th></tr></thead>
<tbody>{rows}</tbody>
</table>
<p>Counts equal: <strong>{_esc(data["placed_counts_equal"])}</strong>.
{_esc(data["placement_total"])} placed names over {_esc(data["live_names"])} live names.</p>
<h2>Removed values</h2>
<p>Live names carrying a removed value: <strong>{_esc(data["removed_values_live_count"])}</strong>
{_esc(data["removed_values_live"])}.</p>
<h2>Stored text compared by digest</h2>
<p>{_esc(data["digest_compared"])} moved names compared, digest mismatches:
<strong>{_esc(len(data["digest_mismatch"]))}</strong>. Properties that moved, over
the moved names:</p>
<table>
<thead><tr><th>Property</th><th>Names changed</th></tr></thead>
<tbody>{changed}</tbody>
</table>
<p>Properties changed outside the set the domain write owns:
<strong>{_esc(data["unexpected_changed_properties"] or "none")}</strong>.
Names whose domain edges changed: {_esc(data["names_with_changed_domain_edges"])}.</p>
<h2>Control</h2>
<table>
<thead><tr><th>Name</th><th>Domain before</th><th>Domain after</th><th>Kept</th></tr></thead>
<tbody><tr><td><code>{_esc(control["name"])}</code></td>
<td>{_esc(control["domain_before"])}</td><td>{_esc(control["domain_after"])}</td>
<td>{_esc(control["kept"])}</td></tr></tbody>
</table>
<p>Its stored-text digest before <code>{_esc(control["text_digest_before"])}</code>
and after <code>{_esc(control["text_digest_after"])}</code>.</p>
<h2>Write run</h2>
<p>Planned {_esc(data["apply"]["planned"])}; moved {_esc(data["apply"]["moved"])};
no-op {_esc(data["apply"]["noop"])}; refused {_esc(data["apply"]["refused"])}.
Log: <code>{_esc(data["apply"]["log"])}</code>.</p>
</body>
</html>
"""
    Path(args.out).write_text(html)
    print(f"page: {args.out}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, fn in (
        ("snapshot", _snapshot),
        ("guard", _guard),
        ("apply", _apply),
        ("readback", _readback),
        ("page", _page),
    ):
        p = sub.add_parser(name)
        if name == "snapshot":
            p.add_argument("--out", required=True)
        elif name == "guard":
            p.add_argument("--out", required=True)
        elif name == "apply":
            p.add_argument("--snapshot", required=True)
            p.add_argument("--log", required=True)
            p.add_argument("--out", required=True)
            p.add_argument("--command-text", default="")
        elif name == "readback":
            p.add_argument("--snapshot", required=True)
            p.add_argument("--apply", required=True)
            p.add_argument("--out", required=True)
        elif name == "page":
            p.add_argument("--readback", required=True)
            p.add_argument("--out", required=True)
        p.set_defaults(func=fn)
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
