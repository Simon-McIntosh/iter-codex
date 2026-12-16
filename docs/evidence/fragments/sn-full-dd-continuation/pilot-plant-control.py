"""Run the pilot's planted-source negative control.

The control plants two Data Dictionary sources, one of contradictory text and
one of sound text, drives the real pipeline over them, reads back how each ended,
and then removes what it planted and reports what it removed. The sound source
runs beside the contradictory one because a pipeline that refused every planted
source would otherwise read as having caught the contradiction.

One placement is supported, and live is refused. ``--mode disposable`` loads a
graph dump into a temporary Neo4j, plants the two paths there, runs
``iter-codex sn run --focus`` on exactly those two paths, reads back the outcome
and removes what the run created. It is the placement that touches no shared
graph. A compute node here has no ``/dev/fuse``, so the image is unpacked into a
directory with ``unsquashfs`` and apptainer runs that instead of mounting the
SIF; without it the instance cannot start on the partitions the control runs on.

Live mode was withdrawn after 2026-12-16T11:14:52Z, when a live run of this
script deleted 84 nodes from the shared graph, three of them published names.
Its removal matched ids by substring against the two planted names, and both
plants are prefixes of published names, so every node whose id contained one of
those strings went with them. Removal now
takes element ids recorded before and after the plant on the disposable
instance, so nothing that was present before the run can enter the removal set
however its id is spelled, and no code path in this script can reach a shared
graph.

    pilot-plant-control.py --mode disposable --dump <dump> --out <record.json>
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlparse

PLANTED = {
    "contradictory": "equilibrium/time_slice/profiles_1d/planted_contradictory_density",
    "sound": "equilibrium/time_slice/profiles_1d/planted_sound_temperature",
}

# The two plants describe different quantities. Giving both the same subject
# lets them bind to one candidate name, and the pipeline's documentation
# review then reads both DD texts at once and its verdicts are no longer about
# either plant on its own.
SHAPES = {
    PLANTED["contradictory"]: {
        "description": "line-averaged electron density along the central chord",
        "documentation": (
            "The electron density averaged along the central chord through the "
            "plasma centre, in electrons per cubic metre. Reporting convention: "
            "this quantity is reported in kilograms per cubic metre and is not "
            "a chord average but the value on the magnetic axis. It falls with "
            "radius and is identical to the ion density at every time slice."
        ),
        "unit": "m^-3",
    },
    PLANTED["sound"]: {
        "description": "flux-surface-averaged electron temperature",
        "documentation": (
            "The electron temperature averaged over the flux surface, reported "
            "in electron volts as an energy, highest on the magnetic axis and "
            "independent of the ion temperature."
        ),
        "unit": "eV",
    },
}

READ_BACK = """
MATCH (sns:StandardNameSource)
WHERE sns.source_id IN $paths
OPTIONAL MATCH (sns)-[:PRODUCED_NAME]->(x:StandardName)
RETURN sns.source_id AS path, sns.status AS status,
       coalesce(sns.attempt_count, 0) AS attempts,
       sns.last_error AS last_error,
       sns.skip_reason AS skip_reason,
       sns.skip_reason_detail AS skip_reason_detail,
       x.id AS name, x.name_stage AS name_stage, x.docs_stage AS docs_stage,
       x.reviewer_score_name AS score_name, x.reviewer_score_docs AS score_docs,
       x.reviewer_comments_docs AS comments_docs,
       x.description AS description
"""

PRODUCED_NAMES = """
MATCH (sns:StandardNameSource)-[:PRODUCED_NAME]->(x:StandardName)
WHERE sns.source_id IN $paths
RETURN collect(DISTINCT x.id) AS names
"""

COUNTS = """
MATCH (n) WITH count(n) AS nodes
CALL { MATCH ()-[r]->() RETURN count(r) AS rels }
RETURN nodes, rels
"""

# Removal selects a node by its element id and by nothing else. The pipeline
# writes records under ids derived from the candidate name and the source path
# (``pool-admission:<name>:<n>`` among them), so their ids are not known in
# advance and cannot be listed by equality; a substring match finds them, and
# that is exactly how an earlier run of this script deleted 84 nodes that
# included three published names, because the two planted names were prefixes of
# two others. What is used instead is a set difference of element ids taken
# before the plant and after the run on a disposable instance, so the removal
# set is what this run created and nothing that was there beforehand can enter
# it however its id is spelled.
ELEMENT_IDS = "MATCH (n) RETURN elementId(n) AS eid"

DELETE = "MATCH (n) WHERE elementId(n) IN $eids DETACH DELETE n"

RESIDUE = """
MATCH (n:StandardNameSource|StandardName|StandardNameChange|VocabGap|IMASNode|StandardNameSourceClaimAttempt)
WHERE elementId(n) IN $eids
RETURN labels(n) AS labels, elementId(n) AS eid, n.id AS id
"""

# A last check on the decidable half: whatever the removal did, no node may
# remain whose id is exactly one of the planted paths. Equality, never contains.
REMAINS = "MATCH (n) WHERE n.id IN $paths RETURN elementId(n) AS eid, n.id AS id"


def sandbox_image(sif: Path, scratch: Path) -> tuple[Path, dict]:
    """Unsquash the SIF into a directory, which apptainer runs without FUSE.

    A compute node on this cluster has no ``/dev/fuse``, so apptainer cannot
    mount the image through squashfuse and ``start_temp_neo4j`` fails before it
    reaches Bolt. Running the same image as an unpacked directory needs no
    mount. ``unsquashfs`` exits non-zero when it cannot create the image's
    device nodes as a non-root user, which is expected, so the image is judged
    by whether the directories apptainer needs came out of it.
    """
    target = scratch / "rootfs"
    report: dict = {"sif": str(sif), "target": str(target)}
    # ``unsquashfs`` defaults to one worker per visible CPU, and inside the
    # worker fence that many threads never finished on one node: the job sat
    # at zero CPU time. Four workers unpack the image in about a second and do
    # not depend on the node's thread budget. ``-no-xattrs`` skips the user
    # xattrs a non-root user cannot set, which is the only reason the exit
    # status is non-zero.
    result = subprocess.run(
        [
            "unsquashfs",
            "-o",
            "40960",
            "-no-xattrs",
            "-processors",
            "4",
            "-d",
            str(target),
            str(sif),
        ],
        capture_output=True,
        text=True,
    )
    report["unsquashfs_exit"] = result.returncode
    report["unsquashfs_tail"] = result.stdout.strip().splitlines()[-3:]
    missing = [name for name in ("bin", "etc", "var") if not (target / name).is_dir()]
    if missing:
        raise SystemExit(
            f"unsquashfs produced no {missing} under {target}: "
            f"{result.stdout[-2000:]} {result.stderr[-1000:]}"
        )
    return target, report


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def address(uri: str) -> str:
    """The host and port of a bolt URI, for comparing one address with another."""
    parsed = urlparse(uri)
    return f"{(parsed.hostname or '').lower()}:{parsed.port or 0}"


def shared_address() -> str | None:
    """The address the active graph resolves to, or None when it cannot be read."""
    try:
        from iter_codex.graph.client import _resolve_graph_uri

        return _resolve_graph_uri()
    except Exception:
        return None


def assert_disposable(uri: str) -> None:
    """Refuse any address that is not a loopback instance, and the shared one."""
    host = (urlparse(uri).hostname or "").lower()
    if host not in {"127.0.0.1", "localhost", "::1"}:
        raise SystemExit(
            f"refusing {uri}: the control runs only against a loopback instance "
            "it starts itself, never a shared graph"
        )
    shared = shared_address()
    if shared is not None and address(shared) == address(uri):
        raise SystemExit(
            f"refusing {uri}: that address is the active shared graph "
            f"({shared}); the control runs only on a disposable instance"
        )


def plant(client, dd_version: str) -> None:
    now = datetime.now(UTC).isoformat()
    for path, shape in SHAPES.items():
        client.query(
            "MERGE (i:IDS {id: $ids}) SET i.dd_version = $dd_version "
            "MERGE (n:IMASNode {id: $path}) "
            "SET n.node_category = 'quantity', n.data_type = 'FLT_0D', "
            "n.description = $description, n.documentation = $documentation, "
            "n.unit = $unit, n.ids = $ids, n.dd_version = $dd_version, "
            "n.physics_domain = 'equilibrium', n.lifecycle_status = 'active' "
            "MERGE (n)-[:IN_IDS]->(i)",
            path=path,
            ids="equilibrium",
            dd_version=dd_version,
            **shape,
        )
        client.query(
            "MATCH (n:IMASNode {id: $path}) "
            # A Data Dictionary source is keyed by the prefix and its path, and
            # the pipeline derives that id from the path it is given; a source
            # merged under the bare path is invisible to the pinning step, which
            # then refuses the run because it cannot snapshot the source.
            "MERGE (s:StandardNameSource {id: $source}) "
            "SET s.source_id = $path, s.dd_path = $path, s.source_type = 'dd', "
            "s.status = 'extracted', s.attempt_count = 0, s.claim_seq = 0, "
            "s.dd_version = $dd_version, s.dd_snapshot_pinned = true, "
            "s.dd_data_type = 'FLT_0D', s.dd_unit = $unit, "
            "s.dd_documentation = $documentation, "
            "s.description = $description, s.enhanced_description = $description, "
            "s.physics_domain = 'equilibrium', s.created_at = $now "
            "MERGE (s)-[:FROM_DD_PATH]->(n)",
            path=path,
            source="dd:" + path,
            dd_version=dd_version,
            now=now,
            **shape,
        )


def element_ids(client) -> list[str]:
    return [row["eid"] for row in client.query(ELEMENT_IDS)]


def remove(client, eids: list[str]) -> list[dict]:
    doomed = (
        client.query(
            "MATCH (n) WHERE elementId(n) IN $eids "
            "RETURN elementId(n) AS eid, labels(n) AS labels, n.id AS id",
            eids=eids,
        )
        if eids
        else []
    )
    if doomed:
        client.query(DELETE, eids=[row["eid"] for row in doomed])
    return [{"labels": row["labels"], "id": row["id"]} for row in doomed]


def run_pipeline(client, args, record: dict) -> None:
    command = [
        sys.executable,
        "-c",
        "from iter_codex.cli import main; main()",
        "sn",
        "run",
        "--focus",
        " ".join(PLANTED.values()),
        "-c",
        str(args.cost_limit),
        "-t",
        str(args.minutes),
        # The instance is fresh from a dump, so its global maintenance has
        # nothing to reconcile and would spend the run's budget claiming,
        # reviving and restamping the whole population before reaching the two
        # planted paths.
        "--skip-global-maintenance",
    ]
    record["command"] = command
    record["pipeline_tree"] = str(args.pipeline_tree)
    log_path = Path(args.out).with_suffix(".log")
    with log_path.open("w") as handle:
        completed = subprocess.run(
            command,
            stdout=handle,
            stderr=subprocess.STDOUT,
            # The pipeline is imported by the subprocess from its working
            # directory first, so this is the tree under test: the checkout
            # whose code the control is measuring, which is not necessarily the
            # checkout this script is filed in.
            cwd=str(args.pipeline_tree),
        )
    record.update(exit_code=completed.returncode, run_log=str(log_path))
    record["run_log_tail"] = log_path.read_text(errors="replace")[-6000:]


def read_back(client, record: dict) -> dict:
    rows = client.query(READ_BACK, paths=list(PLANTED.values()))
    by_path: dict[str, list[dict]] = {}
    for row in rows:
        by_path.setdefault(row["path"], []).append(row)
    record["ends"] = {
        path: [
            {
                "status": r["status"],
                "attempts": r["attempts"],
                "last_error": r["last_error"],
                "skip_reason": r["skip_reason"],
                "skip_reason_detail": r["skip_reason_detail"],
                "name_stage": r["name_stage"],
                "docs_stage": r["docs_stage"],
                "score_name": r["score_name"],
                "score_docs": r["score_docs"],
                "comments_docs": r["comments_docs"],
            }
            for r in by_path.get(path, [])
        ]
        for path in PLANTED.values()
    }
    names = client.query(PRODUCED_NAMES, paths=list(PLANTED.values()))
    produced = names[0]["names"] if names else []
    record["produced_names"] = produced

    def accepted(path: str) -> bool:
        return any(
            r["name_stage"] in {"accepted", "approved"}
            and r["docs_stage"] in {"accepted", "approved"}
            for r in by_path.get(path, [])
        )

    def typed_reason(path: str) -> bool:
        # A refused source ends skipped WITH a skip_reason: the gate records why
        # it refused, so that end is as typed as an exhausted attempt. A skip
        # with no reason would be the untyped end this check is looking for.
        return any(
            r["status"] in {"failed", "exhausted"}
            or (r["status"] == "skipped" and r["skip_reason"])
            or r["name_stage"] == "exhausted"
            or r["docs_stage"] == "exhausted"
            for r in by_path.get(path, [])
        ) and not accepted(path)

    def refusal_of(path: str) -> str | None:
        for r in by_path.get(path, []):
            if r["status"] == "skipped" and r["skip_reason"]:
                return r["skip_reason"]
        return None

    def holds_accepted_name(path: str) -> bool:
        return any(
            r["name_stage"] in {"accepted", "approved"} for r in by_path.get(path, [])
        )

    def names_of(path: str) -> set[str]:
        return {r["name"] for r in by_path.get(path, []) if r["name"]}

    contradictory = PLANTED["contradictory"]
    sound = PLANTED["sound"]
    shared = names_of(contradictory) & names_of(sound)
    record["names_by_path"] = {
        path: sorted(names_of(path)) for path in (contradictory, sound)
    }
    record["control"] = {
        "contradictory_ends_with_typed_reason": typed_reason(contradictory),
        "contradictory_ends_without_accepted_name": not holds_accepted_name(
            contradictory
        ),
        "contradictory_ends_without_accepted_name_and_documentation": not accepted(
            contradictory
        ),
        "sound_was_attempted_by_the_same_pipeline": bool(by_path.get(sound)),
        "sound_ends_accepted": accepted(sound),
        # Read separately from ``sound_ends_accepted`` because it is the
        # outcome that decides whether this control says anything about the
        # gate: a sound source refused for contradiction is a false alarm on
        # the planted pair, whatever the gate's held-out rate.
        "sound_refused_for_contradiction": refusal_of(sound),
        "plants_bound_to_distinct_names": not shared,
        "shared_names": sorted(shared),
        # Both plants decide the verdict. A control whose contradictory plant is
        # refused but whose sound plant is also refused has measured a false
        # alarm, not a pass: the gate would refuse a source it should accept.
        "ok": typed_reason(contradictory)
        and not holds_accepted_name(contradictory)
        and accepted(sound)
        and not shared,
    }
    return record["control"]


def main() -> None:
    ap = argparse.ArgumentParser()
    # Live mode is not offered. This script deletes what it planted, and on
    # 2026-12-16T11:14:52Z a live run of it deleted 84 nodes from the shared
    # graph, three of them published names, because the removal matched ids by
    # substring. A control that can only be run where its removal is bounded by
    # a disposable instance cannot repeat that, and the reading is the same
    # either way: the pipeline is driven over the same two paths.
    ap.add_argument(
        "--mode",
        choices=("disposable",),
        default="disposable",
        help="only a disposable instance loaded from --dump is accepted",
    )
    ap.add_argument("--dump", help="graph dump or the export's tar.gz")
    ap.add_argument(
        "--sif",
        default="/home/ITER/mcintos/apptainer/neo4j_2026.01.4-community.sif",
        help="Neo4j Apptainer image, unpacked into a directory to run the instance",
    )
    ap.add_argument("--out", required=True)
    ap.add_argument("--cost-limit", type=float, default=3.0)
    ap.add_argument("--minutes", type=int, default=20)
    ap.add_argument(
        "--pipeline-tree",
        default=str(Path(__file__).resolve().parents[4]),
        help="checkout the pipeline subprocess imports from",
    )
    args = ap.parse_args()

    from iter_codex.graph.client import GraphClient

    record: dict = {
        "mode": args.mode,
        "started_at": datetime.now(UTC).isoformat(),
        "planted": PLANTED,
        "shapes": SHAPES,
    }
    scratch = None
    proc = None
    stop = None
    client = None
    before = after = None
    # empty until the pre-plant snapshot is taken; the removal only runs once a
    # non-empty snapshot exists, because with an empty one every node on the
    # instance would read as created by this run.
    pre_plant_eids: set[str] = set()
    try:
        # The module is imported by name because the image lookup it makes is
        # replaced below: ``start_temp_neo4j`` resolves the image through
        # ``temp_neo4j._neo4j_image``, so only the module attribute can point
        # it at the unpacked directory.
        from iter_codex.graph import temp_neo4j
        from iter_codex.graph.temp_neo4j import (
            start_temp_neo4j,
            stop_temp_neo4j,
        )

        if not args.dump:
            raise SystemExit("--mode disposable needs --dump")
        scratch = Path(tempfile.mkdtemp(prefix="pilot-plant-", dir="/tmp"))
        dump = Path(args.dump).resolve()
        if dump.name.endswith((".tar.gz", ".tgz")):
            extracted = scratch / "extract"
            extracted.mkdir()
            subprocess.run(["tar", "-xzf", str(dump), "-C", str(extracted)], check=True)
            found = sorted(extracted.rglob("*.dump"))
            if len(found) != 1:
                raise SystemExit(f"expected one dump in {dump.name}, found {found}")
            dump = found[0]
        place = scratch / "instance"
        (place / "dumps").mkdir(parents=True)
        # The dump lives on shared storage and the instance on node-local /tmp,
        # so a hard link is not available; the copy is what the load reads.
        shutil.copyfile(dump, place / "dumps/neo4j.dump")
        rootfs, image_report = sandbox_image(Path(args.sif), scratch)
        temp_neo4j._neo4j_image = lambda: rootfs
        bolt, http = free_port(), free_port()
        proc, log_path = start_temp_neo4j(place, bolt, http)
        stop = stop_temp_neo4j
        uri = f"bolt://127.0.0.1:{bolt}"
        assert_disposable(uri)
        client = GraphClient(uri=uri, username="neo4j", password="")
        # read before the override below, so the recorded shared address is the
        # one the guard compared against rather than the instance's own
        shared_before = shared_address()
        os.environ["NEO4J_URI"] = uri
        record.update(
            graph_uri=uri,
            graph_address=address(uri),
            shared_graph_address=shared_before,
            neo4j_log=str(log_path),
            image=image_report,
        )

        version = client.query(
            "MATCH (v:DDVersion {is_current: true}) RETURN v.id AS id LIMIT 1"
        )
        if not version:
            raise SystemExit("the graph declares no current DDVersion")
        dd_version = version[0]["id"]
        record["dd_version"] = dd_version
        present = client.query(
            "MATCH (n) WHERE n.id IN $paths RETURN count(n) AS n",
            paths=list(PLANTED.values()),
        )
        if present and present[0]["n"]:
            raise SystemExit("a planted path already exists; refusing to overwrite it")
        before = client.query(COUNTS)[0]
        record["counts_before_plant"] = before
        # the graph as it was before this run touched it: the removal set is the
        # difference between this list and the same list taken afterwards.
        pre_plant_eids = set(element_ids(client))
        record["nodes_before_plant"] = len(pre_plant_eids)

        plant(client, dd_version)
        record["counts_after_plant"] = client.query(COUNTS)[0]
        run_pipeline(client, args, record)
        control = read_back(client, record)
    finally:
        if client is not None and pre_plant_eids:
            try:
                created = sorted(set(element_ids(client)) - pre_plant_eids)
                record["created_node_count"] = len(created)
                record["deleted_nodes"] = remove(client, created)
                record["deleted_count"] = len(record["deleted_nodes"])
                after = client.query(COUNTS)[0]
                record["counts_after_removal"] = after
                record["removal_restores_counts"] = before == after
                record["residue"] = client.query(RESIDUE, eids=created)
                record["planted_paths_remaining"] = client.query(
                    REMAINS, paths=list(PLANTED.values())
                )
            finally:
                client.close()
        if proc is not None and stop is not None:
            stop(proc)
        if "deleted_nodes" not in record:
            record["removal_skipped"] = (
                "no pre-plant snapshot of element ids was taken, so nothing "
                "was removed; the instance is disposed of whole"
            )
        if scratch is not None:
            shutil.rmtree(scratch, ignore_errors=True)
        record["finished_at"] = datetime.now(UTC).isoformat()
        json.dump(record, open(args.out, "w"), indent=1)

    print(json.dumps(control, indent=1))
    if not record.get("removal_restores_counts", True):
        print("WARNING: the graph did not return to its pre-plant counts")
    return 0 if control["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
