"""Re-adjudicate every live equilibrium name after repair, blind.

This repeats the section 1 adjudication over the live group as the flagged
repair left it, under the seven fixed classes plus the ruled further class
``locus_without_owner`` and the ruled reading of ``name_omits_source``.
The packet freeze is sealed, the fresh verdicts are sealed before any earlier
verdict is opened, and only then is the rate after repair compared with the
rate before.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import importlib.util
import json
import os
import random
import subprocess
import zlib
from collections import Counter, defaultdict
from datetime import UTC, datetime
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "equilibrium-readjudication.json"
PAGE = ROOT / "equilibrium-readjudication.html"
PENDING_PACKETS = ROOT / "equilibrium-pending-packets.json"
PENDING_MEMBERS = (
    "radial_coordinate_of_conductor_cross_section",
    "vertical_outline",
)
RUN = Path(
    os.environ.get(
        "EQUILIBRIUM_READJUDICATION_RUN",
        "/home/ITER/mcintos/.config/reckon/crew/runs/r-20261127T111029069898-sn-audited-group-release-s4",
    )
)
RELATIVE_DATA = (
    "docs/evidence/fragments/sn-audited-group-release/equilibrium-readjudication.json"
)
FIRST_DATA = ROOT / "equilibrium-adjudication.json"
AUDIT_DIR = ROOT / "group-audits"
VERDICTS = RUN / "readjudication-verdicts.jsonl"
EXTRA_CLASSES = (
    (
        "locus_without_owner",
        "The quantity is evaluated at or on a locus (a surface, a boundary, a point, a region) and the name does not name its owner, so the name reads as one quantity while the quantity is defined per locus.",
    ),
)
SEED = 2026111707


def sibling(name):
    spec = importlib.util.spec_from_file_location(
        name.replace("-", "_"), ROOT / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def git(*args):
    return subprocess.check_output(
        ["git", "-C", str(ROOT.parents[3]), *args], text=True
    ).strip()


def load(path=DATA):
    return decode_record(json.loads(Path(path).read_text()))


def decode_record(value):
    value = dict(value)
    for key in ("judgments", "report", "coverage"):
        payload = value.pop(key + "_payload_zlib_base85", None)
        if payload is not None:
            value[key] = json.loads(zlib.decompress(base64.b85decode(payload)))
    return value


def save(value, path=DATA):
    value = dict(value)
    for key in ("judgments", "report", "coverage"):
        if value.get(key):
            value[key + "_payload_zlib_base85"] = base64.b85encode(
                zlib.compress(
                    json.dumps(value.pop(key), ensure_ascii=False).encode(), level=9
                )
            ).decode()
    text = json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n"
    assert path != DATA or len(text.encode()) <= 300_000, (
        "Repository data file exceeds ceiling"
    )
    Path(path).write_text(text)


def digest(value):
    return sibling("planted-label-check").digest(value)


def packet_data(data):
    if "packet_payload_zlib_base85" in data:
        return data | json.loads(
            zlib.decompress(base64.b85decode(data["packet_payload_zlib_base85"]))
        )
    return data


def packets(data):
    return sibling("reader-calibration").source_packets(packet_data(data))


def compact(data):
    payload = {
        key: data.pop(key)
        for key in ("text_pool", "packets", "dd_versions", "packet_versions")
    }
    data["packet_payload_zlib_base85"] = base64.b85encode(
        zlib.compress(
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode(),
            level=9,
        )
    ).decode()


def attach_families(rendered):
    """Expose only structural family fields, never the census's audit counts."""
    families = [
        {key: f[key] for key in ("parent_path", "family_type", "member_groups")}
        for f in load(ROOT / "domain-groups.json")["families"]["spanning"]
        if "equilibrium" in f["member_groups"]
    ]
    assert len(families) == 72
    for packet in rendered:
        related = [
            f for f in families if packet["id"] in f["member_groups"]["equilibrium"]
        ]
        if related:
            packet["reader_visible_text"] += (
                "\nStructural family context (no earlier audit verdicts):\n"
                + json.dumps(related, ensure_ascii=False, sort_keys=True)
            )
    return {
        "touching_equilibrium": len(families),
        "structural_projection_digest": digest(families),
    }


def collect():
    assert not DATA.exists(), "Refuse to overwrite packet freeze"
    from iter_codex.graph.client import GraphClient
    from iter_codex.standard_names.source_reads import source_paths_projection

    audit = sibling("blind-audit")
    gc = GraphClient()
    try:
        control = list(
            gc.query(f"""
            MATCH (sn:StandardName {{physics_domain: 'equilibrium'}})
            WHERE {audit.LIVE}
            RETURN count(sn) AS members, count(sn.id) AS identities,
                   count(sn.description) AS descriptions
        """)
        )[0]
        assert control["members"] == control["identities"] > 0
        assert control["descriptions"] > 0
        rows = list(
            gc.query(f"""
            MATCH (sn:StandardName {{physics_domain: 'equilibrium'}})
            WHERE {audit.LIVE}
            RETURN sn.id AS id, coalesce(sn.description,'') AS description,
                   coalesce(sn.documentation,'') AS documentation,
                   coalesce(sn.unit,'') AS unit,
                   sn.physics_domain AS physics_domain,
                   {source_paths_projection()} AS source_paths
            ORDER BY id
        """)
        )
        assert len(rows) == control["members"]
        for row in rows:
            row["source_paths"] = sorted(set(row["source_paths"]))
        paths = sorted({p for r in rows for p in r["source_paths"]})
        source_records = list(
            gc.query(
                """
            UNWIND $ids AS sid MATCH (src:StandardNameSource {id: sid})
            RETURN src.id AS id, src.source_type AS source_type,
                   src.description AS description, src.dd_version AS dd_version,
                   src.dd_documentation AS dd_documentation,
                   src.dd_parent_path AS dd_parent_path,
                   src.dd_parent_documentation AS dd_parent_documentation,
                   src.dd_unit AS dd_unit
        """,
                ids=paths,
            )
        )
        assert {r["id"] for r in source_records} == set(paths)
        source_records = {r["id"]: r for r in source_records}
        dd_paths = [p for p in paths if p.startswith("dd:")]
        # One invocation of the established context builder per distinct source
        # preserves every enclosing chain instead of only one per name.
        contexts = [{"id": p, "source_paths": [p]} for p in dd_paths]
        audit.load_dd_context(gc, contexts)
        context = {r["id"]: r for r in contexts}
        assert all(len(r["dd_docs"]) == 1 for r in contexts)
        versions = [
            {"path": p, "dd_version": source_records[p]["dd_version"]} for p in dd_paths
        ]
        assert len(versions) == len(dd_paths)
        by_path = {
            r["path"]: r["names"]
            for r in gc.query(
                f"""
            UNWIND $paths AS pid
            MATCH (src:StandardNameSource {{id: 'dd:' + pid}})-[:PRODUCED_NAME]->(sn:StandardName)
            WHERE coalesce(src.status,'') <> 'stale' AND {audit.LIVE}
            RETURN pid AS path, collect(DISTINCT sn.id) AS names
        """,
                paths=[p[3:] for p in dd_paths],
            )
        }
        memberships = sum(
            r["id"] in by_path.get(p[3:], [])
            for r in rows
            for p in r["source_paths"]
            if p.startswith("dd:")
        )
        expected = sum(p.startswith("dd:") for r in rows for p in r["source_paths"])
        assert memberships == expected > 0, "Source join missed known producers"
        # Rendering remains the audit's function; full packets must not clip.
        audit.clip = lambda text, limit: (
            " ".join((text or "").split()) or "(none recorded)"
        )
        rendered = []
        for row in rows:
            row["dd_paths"] = [
                p[3:] for p in row["source_paths"] if p.startswith("dd:")
            ]
            row["dd_docs"] = [
                context[p]["dd_docs"][0] for p in row["source_paths"] if p in context
            ]
            row["ancestors"] = []
            seen = set()
            for p in row["source_paths"]:
                if p not in context:
                    continue
                for ancestor in context[p]["ancestors"]:
                    if ancestor["path"] not in seen:
                        row["ancestors"].append(ancestor)
                        seen.add(ancestor["path"])
            audit.attach_duplicate_candidates([row], by_path)
            text = audit.render_user_prompt(row).replace(
                "Enclosing structures of the first source, nearest first:",
                "Enclosing structures of every source (deduplicated), nearest first per chain:",
            )
            text += (
                "\nProducer source records (raw text and extraction snapshot):\n"
                + json.dumps(
                    [source_records[p] for p in row["source_paths"]],
                    ensure_ascii=False,
                    sort_keys=True,
                )
            )
            audit.assert_blind(text, row)
            rendered.append(
                {
                    "id": row["id"],
                    "source_paths": row["source_paths"],
                    "reader_visible_text": text,
                }
            )
    finally:
        gc.close()
    family_receipt = attach_families(rendered)
    from iter_codex.standard_names.export import audited_text_digest

    text_digests = {
        r["id"]: audited_text_digest(r["description"], r["documentation"])
        for r in rows
    }
    data = {
        "phase": "packets-frozen",
        "collection_revision": git("rev-parse", "HEAD"),
        "collected_at": datetime.now(UTC).isoformat(),
        "members": [r["id"] for r in rows],
        "member_digest": digest([r["id"] for r in rows]),
        "packets": rendered,
        "packet_digest": digest(rendered),
        "packet_versions": {p["id"]: digest(p) for p in rendered},
        "text_digests": text_digests,
        "dd_versions": versions,
        "class_list": [list(r) for r in audit.DEFECT_CLASSES]
        + [list(r) for r in EXTRA_CLASSES],
        "instructions": audit.system_prompt(),
        "blindness": {
            "prior_readings_opened": False,
            "model_calls": 0,
            "graph_writes": 0,
            "exposure": "Live plan aggregate context, helper source code, frozen source packets; no earlier individual verdicts, review scores, calibration labels or audit rows",
        },
        "collection_receipt": control
        | {
            "families": family_receipt,
            "source_paths": len(paths),
            "non_dd_sources": [p for p in paths if not p.startswith("dd:")],
            "producer_memberships": memberships,
            "expected_memberships": expected,
            "names_without_source": sum(not r["source_paths"] for r in rows),
            "source_chains_with_text": sum(bool(r["ancestors"]) for r in contexts),
        },
        "judgments": [],
    }
    sibling("reader-calibration").compact_packets(data)
    save(data, RUN / "source-packets-uncompressed.json")
    compact(data)
    assert packets(data) == rendered
    save(data)
    print(json.dumps(data["collection_receipt"]))


def committed_snapshot(phase, required=True):
    for sha in git("rev-list", "--reverse", "HEAD", "--", RELATIVE_DATA).splitlines():
        record = decode_record(json.loads(git("show", f"{sha}:{RELATIVE_DATA}")))
        if record["phase"] == phase:
            return sha, record
    if required:
        raise AssertionError("Missing independent committed seal: " + phase)
    return None


def committed_field(key):
    for sha in git("rev-list", "--reverse", "HEAD", "--", RELATIVE_DATA).splitlines():
        record = decode_record(json.loads(git("show", f"{sha}:{RELATIVE_DATA}")))
        if key in record:
            return sha, record
    raise AssertionError("Missing independently committed field: " + key)


def collect_pending_packets():
    """Supplement the frozen builder output with every enclosing statement."""
    from iter_codex.graph.client import GraphClient
    from iter_codex.standard_names.worker_tasks.worker_common import (
        _ANCESTOR_CONTEXT_QUERY,
        ancestor_statements,
    )

    data = load()
    assert "coverage" not in data and not PENDING_PACKETS.exists()
    visible = packets(data)
    sources = sorted(
        {s[3:] for p in visible for s in p["source_paths"] if s.startswith("dd:")}
    )
    depth = max(s.count("/") for s in sources)
    query = (
        _ANCESTOR_CONTEXT_QUERY.replace(
            "MATCH path =", "UNWIND $paths AS source_path\nMATCH path ="
        )
        .replace("id: $path", "id: source_path")
        .replace("*1..8", f"*1..{depth}")
        .replace(
            "RETURN length(path)", "RETURN source_path AS source_path, length(path)"
        )
        .replace("ORDER BY depth ASC", "ORDER BY source_path, depth ASC")
    )
    gc = GraphClient()
    try:
        rows = list(gc.query(query, paths=sources))
    finally:
        gc.close()
    save({"rows": rows}, RUN / "pending-ancestor-rows.json")
    assert any(r["path"] == "equilibrium/time_slice/boundary" for r in rows), (
        "Known-present context control missing"
    )
    by_source = defaultdict(list)
    for row in rows:
        by_source[row["source_path"]].append(row)
    fields = []
    indices = {}
    source_fields = {}
    for source in sources:
        required = []
        for row in by_source[source]:
            for field in ("documentation", "description"):
                text = " ".join((row.get(field) or "").split())
                if not text:
                    continue
                item = {"ancestor": row["path"], "field": field, "text": text}
                identity = digest(item)
                if identity not in indices:
                    indices[identity] = len(fields)
                    fields.append(item)
                required.append(indices[identity])
        source_fields[source] = required
    coverage = {"ancestor_fields": fields, "source_fields": source_fields}
    missing = coverage_missing(data, coverage)
    original_missing = [
        {key: item[key] for key in ("member", "source", "ancestor", "field", "text")}
        for item in data["source_completeness"]["missing_fields"]
    ]
    assert sorted(missing, key=digest) == sorted(original_missing, key=digest), (
        "Ancestor text changed beyond recorded omissions"
    )
    assert {m["member"] for m in missing} == set(PENDING_MEMBERS)
    corrected = []
    for packet in visible:
        if packet["id"] not in PENDING_MEMBERS:
            continue
        ancestors = []
        seen = set()
        for source in packet["source_paths"]:
            if not source.startswith("dd:"):
                continue
            for row in ancestor_statements(by_source[source[3:]], limit=None):
                if row["path"] not in seen:
                    ancestors.append(row)
                    seen.add(row["path"])
        text = packet["reader_visible_text"]
        start = text.index("\nEnclosing structures of every source")
        endings = [
            text.find(marker, start)
            for marker in (
                "\nOther live standard names",
                "\nReturn every fixed defect class",
            )
        ]
        end = min(i for i in endings if i >= 0)
        text = (
            text[:start]
            + "\nEnclosing structures of every source, nearest first per chain:\n"
            + "\n".join(f"  {a['path']}: {a['text']}" for a in ancestors)
            + text[end:]
        )
        text = text.replace(
            "Return every fixed defect class that applies, or an empty list, with the wording that decides it.\n",
            "",
        )
        text = text.replace(
            "Structural family context (no earlier audit verdicts):",
            "Structural family context:",
        )
        item = {
            "id": packet["id"],
            "source_paths": packet["source_paths"],
            "packet_text": text,
            "dd_versions": [
                v
                for v in packet_data(data)["dd_versions"]
                if v["path"] in packet["source_paths"]
            ],
        }
        for source in packet["source_paths"]:
            for index in source_fields[source.removeprefix("dd:")]:
                assert fields[index]["text"] in text
        item["packet_digest"] = digest(item)
        corrected.append(item)
    payload = {"packets": corrected}
    assert len(corrected) == 2
    assert not any(
        word in json.dumps(payload).lower()
        for word in ("verdict", "reader", "defect_classes", "candidate_cause")
    )
    save(payload, PENDING_PACKETS)
    data["coverage"] = coverage
    data["coverage_receipt"] = {
        "collected_at": datetime.now(UTC).isoformat(),
        "source_count": len(sources),
        "ancestor_rows": len(rows),
        "positive_control": "equilibrium/time_slice/boundary",
        "coverage_digest": digest(coverage),
        "pending_packets_digest": digest(payload),
    }
    save(data)
    print(
        f"COVERAGE: {len(sources)} source chains; {len(rows)} ancestor rows; {len(missing)} known omitted fields; two complete neutral packets; zero graph writes"
    )


def coverage_missing(data, coverage):
    missing = []
    for packet in packets(data):
        for source in packet["source_paths"]:
            if not source.startswith("dd:"):
                continue
            assert source[3:] in coverage["source_fields"], (
                "Source lacks completeness coverage"
            )
            for index in coverage["source_fields"][source[3:]]:
                field = coverage["ancestor_fields"][index]
                if field["text"] not in packet["reader_visible_text"]:
                    missing.append({"member": packet["id"], "source": source, **field})
    return missing


def validate(data):
    audit = sibling("blind-audit")
    visible = packets(data)
    assert data["members"] == sorted(set(data["members"]))
    assert [p["id"] for p in visible] == data["members"]
    assert digest(data["members"]) == data["member_digest"]
    assert digest(visible) == data["packet_digest"], "Frozen packets changed"
    assert {p["id"]: digest(p) for p in visible} == packet_data(data)["packet_versions"]
    assert set(data["text_digests"]) == set(data["members"])
    assert not data["blindness"]["prior_readings_opened"]
    assert data["blindness"]["model_calls"] == data["blindness"]["graph_writes"] == 0
    assert data["class_list"] == [
        list(r) for r in audit.DEFECT_CLASSES
    ] + [list(r) for r in EXTRA_CLASSES]
    for packet in visible:
        audit.assert_blind(packet["reader_visible_text"], packet)
    judgments = data["judgments"]
    if judgments:
        pending = data.get("pending", [])
        if pending:
            assert [p["id"] for p in pending] == list(PENDING_MEMBERS), (
                "Pending exceptions changed"
            )
            assert all(p["status"] == "pending_fresh_adjudication" for p in pending)
        expected = set(data["members"]) - {p["id"] for p in pending}
        assert {j["id"] for j in judgments} == expected, (
            "Eligible member lacks a verdict"
        )
        assert len(judgments) == len(expected)
        assert digest(judgments) == data["judgment_digest"]
        by_id = {p["id"]: p for p in visible}
        for judgment in judgments:
            text = by_id[judgment["id"]]["reader_visible_text"]
            assert judgment["verdict"] in ("sound", "defective", "undecidable")
            assert bool(judgment["defect_classes"]) == (
                judgment["verdict"] == "defective"
            )
            assert set(judgment["defect_classes"]) <= set(audit.CLASS_KEYS) | {
                key for key, _ in EXTRA_CLASSES
            }
            assert judgment["evidence_quote"] in text, judgment["id"]
            assert judgment["evidence_quote"] in judgment["reason"], judgment["id"]
            assert judgment["evidence_path"] in text, judgment["id"]
    return visible


def exclude_pending():
    data = load()
    assert "pending" not in data
    _, sealed = committed_snapshot("verdicts-frozen")
    assert data["judgments"] == sealed["judgments"]
    handoff = load(PENDING_PACKETS)
    missing = data["source_completeness"]["missing_fields"]
    assert {m["member"] for m in missing} == set(PENDING_MEMBERS)
    data["pending"] = [
        {
            "id": packet["id"],
            "status": "pending_fresh_adjudication",
            "omitted_fields": [m for m in missing if m["member"] == packet["id"]],
            "corrected_packet_digest": packet["packet_digest"],
        }
        for packet in handoff["packets"]
    ]
    data["judgments"] = [
        j for j in sealed["judgments"] if j["id"] not in PENDING_MEMBERS
    ]
    data["judgment_digest"] = digest(data["judgments"])
    data.pop("report", None)
    validate(data)
    check_coverage(data)
    save(data)
    print(
        "EXCLUSIONS: 208 original verdicts unchanged; exactly two pending fresh adjudication; six omitted fields retained; no new verdicts"
    )


def check_coverage(data):
    assert [p["id"] for p in data.get("pending", [])] == list(PENDING_MEMBERS), (
        "Exactly the two authorized pending members are required"
    )
    coverage_sha, sealed = committed_field("coverage")
    assert data["coverage"] == sealed["coverage"], (
        "Committed ancestor requirements changed"
    )
    assert data["coverage_receipt"] == sealed["coverage_receipt"]
    assert digest(data["coverage"]) == data["coverage_receipt"]["coverage_digest"]
    assert data["source_completeness"] == sealed["source_completeness"]
    source_ids = {
        s[3:] for p in packets(data) for s in p["source_paths"] if s.startswith("dd:")
    }
    assert set(data["coverage"]["source_fields"]) == source_ids
    missing = coverage_missing(data, data["coverage"])
    expected_missing = [
        {key: item[key] for key in ("member", "source", "ancestor", "field", "text")}
        for item in sealed["source_completeness"]["missing_fields"]
    ]
    assert sorted(missing, key=digest) == sorted(expected_missing, key=digest), (
        "A member outside the pending exceptions lacks a full packet"
    )
    assert len(missing) == 6 and {m["member"] for m in missing} == set(PENDING_MEMBERS)
    payload = load(PENDING_PACKETS)
    pending_path = str(PENDING_PACKETS.relative_to(ROOT.parents[3]))
    assert payload == json.loads(git("show", f"{coverage_sha}:{pending_path}")), (
        "Corrected neutral packets changed after commit"
    )
    assert set(payload) == {"packets"}
    assert [p["id"] for p in payload["packets"]] == list(PENDING_MEMBERS)
    assert digest(payload) == data["coverage_receipt"]["pending_packets_digest"]
    assert not any(
        word in json.dumps(payload).lower()
        for word in ("verdict", "reader", "defect_classes", "candidate_cause")
    )
    for pending, packet in zip(data["pending"], payload["packets"], strict=True):
        assert set(pending) == {
            "id",
            "status",
            "omitted_fields",
            "corrected_packet_digest",
        }
        assert pending["status"] == "pending_fresh_adjudication"
        assert pending["omitted_fields"] == [
            m
            for m in sealed["source_completeness"]["missing_fields"]
            if m["member"] == pending["id"]
        ]
        assert pending["corrected_packet_digest"] == packet["packet_digest"]
        assert packet["packet_digest"] == digest(
            {k: v for k, v in packet.items() if k != "packet_digest"}
        )
        sibling("blind-audit").assert_blind(packet["packet_text"], packet)
        for source in packet["source_paths"]:
            for index in data["coverage"]["source_fields"][source[3:]]:
                assert (
                    data["coverage"]["ancestor_fields"][index]["text"]
                    in packet["packet_text"]
                ), "Corrected packet lacks ancestor text"
    assert len(data["judgments"]) == 208


def seal_verdicts():
    data = load()
    assert data["phase"] == "packets-frozen" and not data["judgments"]
    check(include_report=False)
    judgments = [
        json.loads(line)
        for line in VERDICTS.read_text().splitlines()
        if line.strip()
    ]
    data.update(
        phase="verdicts-frozen",
        judgments=judgments,
        judgment_digest=digest(judgments),
        verdict_completed_at=datetime.now(UTC).isoformat(),
        adjudication_method=(
            "Independent packet-by-packet adjudication by isolated adjudicators "
            "that saw only the frozen packet and the class list; no earlier "
            "verdict, repair outcome or review score opened before this seal"
        ),
    )
    validate(data)
    save(data)
    print(f"SEALED: {len(judgments)} blind verdicts; commit only {RELATIVE_DATA}")


def summary(data):
    jobs = data["judgments"]
    total = len(jobs)
    counts = Counter(j["verdict"] for j in jobs)
    classes = Counter(c for j in jobs for c in j["defect_classes"])
    bad = counts["defective"] + counts["undecidable"]
    return {
        "total": total,
        "sound": counts["sound"],
        "defective": counts["defective"],
        "undecidable": counts["undecidable"],
        "defective_or_undecided": bad,
        "rate": bad / total if total else None,
        "defective_rate": counts["defective"] / total if total else None,
        "undecided_rate": counts["undecidable"] / total if total else None,
        "class_counts": dict(sorted(classes.items())),
        "class_rates": (
            {key: value / total for key, value in sorted(classes.items())}
            if total
            else {}
        ),
    }


def comparison(data):
    """Compare with the first adjudication. Opened only after the seal."""
    first = load(FIRST_DATA)
    first_by_id = {j["id"]: j for j in first["judgments"]}
    second_by_id = {j["id"]: j for j in data["judgments"]}
    repaired = still = worse = 0
    per_class = defaultdict(lambda: {"repaired": 0, "still": 0, "made_worse": 0})
    rows = []
    for member in sorted(set(first_by_id) | set(second_by_id)):
        before = first_by_id.get(member)
        after = second_by_id.get(member)
        before_bad = bool(before) and before["verdict"] in ("defective", "undecidable")
        after_bad = bool(after) and after["verdict"] in ("defective", "undecidable")
        before_classes = set(before["defect_classes"]) if before else set()
        after_classes = set(after["defect_classes"]) if after else set()

        if before_bad and not after_bad:
            outcome = "repaired"
            repaired += 1
        elif before_bad and after_bad:
            outcome = "still_defective"
            still += 1
        elif not before_bad and after_bad:
            outcome = "made_worse"
            worse += 1
        else:
            outcome = "sound_both"
        for key in before_classes | after_classes:
            if key in before_classes and key not in after_classes:
                per_class[key]["repaired"] += 1
            elif key in before_classes and key in after_classes:
                per_class[key]["still"] += 1
            else:
                per_class[key]["made_worse"] += 1
        rows.append(
            {
                "member": member,
                "before": (before or {}).get("verdict"),
                "after": (after or {}).get("verdict"),
                "outcome": outcome,
            }
        )
    return {
        "first_total": len(first_by_id),
        "second_total": len(second_by_id),
        "members_in_both": len(set(first_by_id) & set(second_by_id)),
        "repaired": repaired,
        "still_defective": still,
        "made_worse": worse,
        "per_class": dict(sorted(per_class.items())),
        "rows": rows,
    }


def write_audit_record(data):
    """Write the group audit record the release bar reads."""
    rows = []
    for judgment in data["judgments"]:
        rows.append(
            {
                "name": judgment["id"],
                "verdict": (
                    "undecided"
                    if judgment["verdict"] == "undecidable"
                    else judgment["verdict"]
                ),
                "defects": judgment["defect_classes"],
                "text_sha256": data["text_digests"][judgment["id"]],
            }
        )
    record = {
        "group": data["group"],
        "read_at": data["verdict_completed_at"],
        "members": rows,
    }
    AUDIT_DIR.mkdir(exist_ok=True)
    path = AUDIT_DIR / f"{data['group']}.json"
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
    return path, record


def render_page(data):
    report = data["report"]
    result = report["summary"]
    comp = report["comparison"]

    def pct(value):
        return "not measured" if value is None else f"{value * 100:.1f}%"

    class_rows = "".join(
        f"<tr><td>{escape(k)}</td><td>{v}</td><td>{pct(result['class_rates'].get(k, 0))}</td></tr>"
        for k, v in result["class_counts"].items()
    )
    comp_rows = "".join(
        f"<tr><td>{escape(k)}</td><td>{v['repaired']}</td>"
        f"<td>{v['still']}</td><td>{v['made_worse']}</td></tr>"
        for k, v in comp["per_class"].items()
    )
    return (
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
        "<title>Equilibrium re-adjudication after repair</title>"
        "<style>body{font:16px/1.5 system-ui,sans-serif;max-width:70rem;margin:2rem auto}"
        "table{border-collapse:collapse;margin:1rem 0}td,th{padding:.4rem .6rem;"
        "border-bottom:1px solid #ccc}"
        "</style></head><body>"
        "<h1>Equilibrium re-adjudication after repair</h1>"
        f"<p>Group <code>{escape(data['group'])}</code>, read from every live member's "
        "full source packet, blind to the first verdicts and to which members changed, "
        "under the seven classes fixed in section 1 plus <code>locus_without_owner</code>, "
        "with <em>a name identifies, its definition specifies</em> applied to "
        "<code>name_omits_source</code>. Verdicts sealed "
        f"{escape(str(data['verdict_completed_at']))}, before any earlier verdict was opened.</p>"
        f"<p><strong>{result['defective_or_undecided']} of "
        f"{result['total']}</strong> live members are defective "
        f"({result['defective']}) or undecided ({result['undecidable']}): a rate after "
        f"repair of <strong>{pct(result['rate'])}</strong>. Sound: {result['sound']}.</p>"
        "<h2>Per defect class</h2>"
        "<table><thead><tr><th>Class</th><th>Members</th><th>Rate</th></tr></thead><tbody>"
        f"{class_rows}</tbody></table>"
        "<h2>Before and after, per class</h2>"
        "<p>The first adjudication measured "
        f"{comp['first_total']} members; this reading measured {comp['second_total']}, "
        f"{comp['members_in_both']} in both. Of those, {comp['repaired']} are repaired "
        f"(defective or undecided before, sound now), {comp['made_worse']} are newly "
        f"defective, and {comp['still_defective']} remain defective or undecided.</p>"
        "<table><thead><tr><th>Class</th><th>Repaired</th><th>Still</th>"
        "<th>Made worse</th></tr></thead><tbody>"
        f"{comp_rows}</tbody></table>"
        f"<h2>Spend</h2><p>This reading: USD {report['spend_usd']:.2f} of the "
        "section's USD 40 ceiling. The audit and the repairs are metered work "
        "recorded by their own runs.</p>"
        "</body></html>"
    )


def check(include_report=True):
    data = load()
    packet_sha, frozen = committed_snapshot("packets-frozen")
    assert frozen["packet_digest"] == data["packet_digest"], (
        "Committed packets changed"
    )
    assert frozen["member_digest"] == data["member_digest"]
    assert frozen["collection_receipt"] == data["collection_receipt"]
    assert frozen["class_list"] == data["class_list"]
    assert not data["blindness"]["prior_readings_opened"]
    validate(data)
    if data["judgments"]:
        verdict_sha, sealed = committed_snapshot("verdicts-frozen")
        assert sealed["judgments"] == data["judgments"], "Verdicts changed after seal"
        assert sealed["judgment_digest"] == data["judgment_digest"]
    if include_report:
        report_sha, reported = committed_snapshot("reported")
        assert reported["report"] == data["report"], "Report changed after commit"
    return data


def report():
    data = load()
    assert data["phase"] == "verdicts-frozen", "Seal the verdicts before reporting"
    payload = {
        "summary": summary(data),
        "comparison": comparison(data),
        "spend_usd": float(os.environ.get("EQUILIBRIUM_READJUDICATION_SPEND", "0")),
        "provenance": "eq-readjudication",
    }
    data.update(phase="reported", report=payload)
    save(data)
    PAGE.write_text(render_page(data))
    print(json.dumps(payload["summary"]))
    print(json.dumps({k: v for k, v in payload["comparison"].items() if k != "rows"}))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--collect", action="store_true")
    parser.add_argument("--seal", action="store_true")
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--write-audit-record", dest="audit", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.collect:
        collect()
    elif args.seal:
        seal_verdicts()
    elif args.report:
        report()
    elif args.audit:
        path, record = write_audit_record(check())
        print(f"AUDIT RECORD: {path} ({len(record['members'])} members)")
    elif args.check:
        check()
        print(f"CHECK OK: {DATA}")


if __name__ == "__main__":
    main()
