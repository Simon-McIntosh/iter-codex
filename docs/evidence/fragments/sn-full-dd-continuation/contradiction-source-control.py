"""Read the source-text seat on a disposable graph, planted and gated.

Two arms, one instance:

**The population.** Every labelled source text — thirty that contradict
themselves and thirty that do not — is planted as a Data Dictionary path with
its own text, read back out of the graph it was planted in, and put through
the generate-name pool's own batch processor, which is what the orchestrator
calls for every claimed source. Every refused source must end with the typed
skip reason recorded in the graph and be absent from what the composer is
handed; no more than one sound source in twenty may be refused; and the
gate's verdict on each source must be the verdict the fitted bar gives that
same source, which is what shows the wiring reproduces the measured seat
rather than some other judgment.

**The three paths.** One contradicted, one sound and one sound that restates
its unit twice go through the same gate in a batch of their own, so the
refusal of a source sitting beside sound ones is demonstrated rather than
assumed.

The processor is reached through the spec the orchestrator builds
(``_build_pool_specs`` → the ``generate_name`` pool's process adapter), so the
path exercised is the one a run takes. The composer is replaced at its own
boundary — the module symbol the processor resolves when it calls it — because
whether a name is composed is a different seat; what is measured here is which
items reach it, and the production skip writer records the refusals against
the graph carrying the planted texts.

The instance is a temporary Neo4j loaded from a dump, started on loopback. The
image is a rootfs unsquashed from the Apptainer SIF, because a compute node has
no FUSE and the SIF cannot be mounted there. Nothing is removed by pattern: the
element ids are snapshotted before planting, and the removal deletes exactly
the difference, so the dump comes back to what it was.

    python contradiction-source-control.py --dump <dump> --sif <image.sif> \\
        --out contradiction-source-control.json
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

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
LABELS = HERE / "contradiction-labelled-sources.json"
FIT = HERE / "contradiction-fit-results.json"


def load(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


PLANT_IDS = "equilibrium"
ELEMENT_IDS = "MATCH (n) RETURN elementId(n) AS eid"
DELETE = "MATCH (n) WHERE elementId(n) IN $eids DETACH DELETE n"

SKIPS = """
MATCH (s:StandardNameSource)
WHERE s.source_id IN $paths AND s.skip_reason IS NOT NULL
RETURN s.source_id AS path, s.skip_reason AS reason,
       s.skip_reason_detail AS detail, s.status AS status
"""

ENDS = """
MATCH (s:StandardNameSource {source_id: $path})
OPTIONAL MATCH (s)-[:PRODUCED_NAME]->(x:StandardName)
WITH s, collect(DISTINCT x.id) AS names,
     collect(DISTINCT x.name_stage) AS name_stages,
     collect(DISTINCT x.docs_stage) AS docs_stages
RETURN s.status AS status, s.skip_reason AS skip_reason, names,
       name_stages, docs_stages
"""


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def assert_loopback(uri: str) -> None:
    host = uri.split("//", 1)[-1].split(":", 1)[0].lower()
    if host not in {"127.0.0.1", "localhost", "::1"}:
        raise SystemExit(f"refusing {uri}: this control only runs on loopback")


def sandbox_image(sif: Path, scratch: Path) -> tuple[Path, dict]:
    """Unsquash the SIF into a directory, which apptainer can run without FUSE.

    unsquashfs exits non-zero when it cannot make the image's device nodes as a
    non-root user, which is expected here, so the image is judged by whether the
    directories apptainer needs actually came out of it.
    """
    target = scratch / "rootfs"
    report: dict = {"sif": str(sif), "target": str(target)}
    if target.exists():
        report["reused"] = True
        return target, report
    result = subprocess.run(
        ["unsquashfs", "-o", "40960", "-d", str(target), str(sif)],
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


def plant(client, sources: list[dict], dd_version: str) -> None:
    now = datetime.now(UTC).isoformat()
    for ids in sorted({source["path"].split("/", 1)[0] for source in sources}):
        client.query("MERGE (:IDS {id: $ids})", ids=ids)
    for source in sources:
        ids = source["path"].split("/", 1)[0]
        client.query(
            "MERGE (n:IMASNode {id: $path}) "
            "SET n.node_category = 'quantity', n.data_type = 'FLT_0D', "
            "n.description = $description, n.documentation = $documentation, "
            "n.unit = $unit, n.ids = $ids, n.dd_version = $dd_version, "
            "n.physics_domain = 'equilibrium', n.lifecycle_status = 'active' "
            "WITH n MATCH (i:IDS {id: $ids}) MERGE (n)-[:IN_IDS]->(i)",
            path=source["path"],
            description=source["description"],
            documentation=source["documentation"],
            unit=source["declared_unit"],
            ids=ids,
            dd_version=dd_version,
        )
        client.query(
            "MATCH (n:IMASNode {id: $path}) "
            "MERGE (s:StandardNameSource {id: 'dd:' + $path}) "
            "SET s.source_id = $path, s.dd_path = $path, s.source_type = 'dd', "
            "s.status = 'pending', s.attempt_count = 0, s.claim_seq = 0, "
            "s.dd_version = $dd_version, s.dd_snapshot_pinned = true, "
            "s.dd_data_type = 'FLT_0D', s.dd_unit = $unit, "
            "s.dd_documentation = $documentation, "
            "s.description = $description, s.enhanced_description = $description, "
            "s.physics_domain = 'equilibrium', s.created_at = $now "
            "MERGE (s)-[:FROM_DD_PATH]->(n)",
            path=source["path"],
            description=source["description"],
            documentation=source["documentation"],
            unit=source["declared_unit"],
            dd_version=dd_version,
            now=now,
        )


def child_graph_uri(dd_version: str) -> dict:
    """Report the URI and DD version a pipeline subprocess resolves to."""
    env = dict(os.environ)
    env["IMAS_DD_VERSION"] = dd_version
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            "from iter_codex.settings import get_dd_version, get_graph_uri;"
            "print(get_graph_uri()); print(get_dd_version())",
        ],
        cwd=str(REPO),
        env=env,
        capture_output=True,
        text=True,
    )
    lines = completed.stdout.strip().splitlines()
    return {
        "uri": lines[0] if lines else None,
        "dd_version": lines[1] if len(lines) > 1 else None,
        "returncode": completed.returncode,
        "stderr_tail": completed.stderr[-800:],
    }


READ_BACK = """
UNWIND $paths AS path
MATCH (n:IMASNode {id: path})
RETURN path, n.description AS description,
       n.documentation AS documentation, n.unit AS unit
"""


def read_back(client, paths: list[str]) -> list[dict]:
    """Read each planted source's text from the graph it was planted in."""
    rows = client.query(READ_BACK, paths=paths)
    return [
        {
            "id": f"dd:{row['path']}",
            "path": row["path"],
            "source_id": row["path"],
            "source_type": "dd",
            "claim_token": "contradiction-control",
            "description": row.get("description") or "",
            "documentation": row.get("documentation") or "",
            "unit": row.get("unit") or "",
        }
        for row in rows
    ]


def run_pool(items: list[dict]) -> tuple[set[str], list[str]]:
    """Drive the generate-name pool's processor; return what reached the composer.

    The spec comes from ``_build_pool_specs``, the same constructor the pool
    orchestrator uses, and its process adapter is called the way ``pool_loop``
    calls it. The gate inside that processor reads the seat, records a typed
    skip row through the production writer for each refused item, and drops it
    from the batch before composition. The composer is replaced at the module
    symbol the processor resolves, and its input is what the gate is proved on.
    """
    import asyncio
    import logging

    from iter_codex.standard_names import loop
    from iter_codex.standard_names.worker_tasks import worker_compose_batches

    logging.basicConfig(level=logging.INFO)
    spec = next(
        built
        for built in loop._build_pool_specs(object(), asyncio.Event())
        if built.name == "generate_name"
    )
    composed: list[str] = []

    async def _compose(batch, *args, **kwargs):
        composed.extend(str(item["source_id"]) for item in batch)
        return len(batch)

    original = worker_compose_batches.compose_batch
    worker_compose_batches.compose_batch = _compose
    try:
        asyncio.run(spec.process({"items": [dict(item) for item in items]}))
    finally:
        worker_compose_batches.compose_batch = original
    return set(composed), composed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True)
    ap.add_argument("--sif", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from iter_codex.graph import temp_neo4j
    from iter_codex.graph.client import GraphClient
    from iter_codex.standard_names import source_contradiction as sc

    labels = json.loads(LABELS.read_text(encoding="utf-8"))["sources"]
    record: dict = {
        "started_at": datetime.now(UTC).isoformat(),
        "dump": str(args.dump),
        "bar": sc.SOURCE_CONTRADICTION_SEAT.threshold,
        "population": {
            "sources": len(labels),
            "contradictory": sum(1 for s in labels if s["label"] == "contradictory"),
            "sound": sum(1 for s in labels if s["label"] == "sound"),
        },
    }
    scratch = Path(tempfile.mkdtemp(prefix="contradiction-control-", dir="/tmp"))
    proc = None
    client = None
    pre_eids: set[str] = set()
    try:
        rootfs, image_report = sandbox_image(Path(args.sif), scratch)
        temp_neo4j._neo4j_image = lambda: rootfs
        place = scratch / "instance"
        (place / "dumps").mkdir(parents=True)
        shutil.copyfile(Path(args.dump).resolve(), place / "dumps/neo4j.dump")
        bolt, http = free_port(), free_port()
        proc, log_path = temp_neo4j.start_temp_neo4j(place, bolt, http)
        uri = f"bolt://127.0.0.1:{bolt}"
        assert_loopback(uri)
        client = GraphClient(uri=uri, username="neo4j", password="")
        os.environ["NEO4J_URI"] = uri
        record["instance"] = {"uri": uri, "rootfs": str(rootfs), "image": image_report}
        record["counts_before_plant"] = client.query(
            "MATCH (n) RETURN count(n) AS nodes"
        )[0]
        pre_eids = {row["eid"] for row in client.query(ELEMENT_IDS)}
        record["nodes_before_plant"] = len(pre_eids)
        current_dd = client.query(
            "MATCH (v:DDVersion {is_current: true}) RETURN v.id AS id LIMIT 1"
        )[0]["id"]
        record["dd_version_used"] = current_dd
        record["child_resolution"] = child_graph_uri(current_dd)
        if record["child_resolution"]["uri"] != uri:
            raise RuntimeError(
                "the pipeline subprocess resolves "
                f"{record['child_resolution']['uri']!r}, not this instance's "
                f"{uri!r}; refusing to drive it"
            )

        # Arm one: the whole labelled population, planted and gated.
        population_paths = [source["path"] for source in labels]
        plant(client, labels, dd_version=current_dd)
        population_items = read_back(client, population_paths)
        record["population_arm_read_back"] = len(population_items)
        population_kept, population_composed = run_pool(population_items)
        skips = client.query(SKIPS, paths=population_paths)
        skipped = {row["path"]: row for row in skips}
        by_label: dict[str, dict] = {"contradictory": {}, "sound": {}}
        for source in labels:
            row = skipped.get(source["path"])
            by_label[source["label"]][source["id"]] = (
                {
                    "skipped": True,
                    "reason": row["reason"],
                    "detail": row["detail"],
                    "kind": source["kind"],
                }
                if row
                else {"skipped": False, "kind": source["kind"]}
            )
        fit_rows = {
            row["id"]: row
            for row in load(FIT)["rows"]
            if row["probability"] is not None
        }
        fit_bar = load(FIT)["bar"]
        labels_by_id = {source["id"]: source for source in labels}
        measured_refusals = [
            source
            for source in labels
            if source["id"] in fit_rows
            and fit_rows[source["id"]]["probability"] >= fit_bar
        ]
        fit_contradictory_refused = sum(
            1 for source in measured_refusals if source["label"] == "contradictory"
        )
        fit_sound_refused = sum(
            1 for source in measured_refusals if source["label"] == "sound"
        )
        disagreements = [
            source["id"]
            for source in labels
            if (skipped.get(source["path"]) is not None)
            != (fit_rows.get(source["id"], {}).get("probability", 0.0) >= fit_bar)
        ]
        refused_contradictory = [
            source
            for source in labels
            if source["label"] == "contradictory" and source["path"] in skipped
        ]
        sound_refused = [
            source
            for source in labels
            if source["label"] == "sound" and source["path"] in skipped
        ]
        record["population_arm"] = {
            "kept_after_gate": len(population_kept),
            "reached_the_composer": len(population_composed),
            "gate_path": "generate_name PoolSpec process adapter",
            "skipped_total": len(skipped),
            "contradictory_total": len(by_label["contradictory"]),
            "contradictory_refused": len(refused_contradictory),
            "sound_total": len(by_label["sound"]),
            "sound_refused": len(sound_refused),
            "refused_absent_from_batch": all(
                source["path"] not in population_kept
                for source in refused_contradictory + sound_refused
            ),
            "every_kept_source_reached_the_composer": population_kept
            == set(population_composed),
            "reasons": sorted({row["reason"] for row in skips}),
            "agrees_with_the_measured_seat": {
                "bar": fit_bar,
                "sources_compared": len(labels),
                "measured_contradictory_refused": fit_contradictory_refused,
                "measured_sound_refused": fit_sound_refused,
                "per_source_disagreements": [
                    {
                        "id": source_id,
                        "path": labels_by_id[source_id]["path"],
                        "label": labels_by_id[source_id]["label"],
                        "refused_here": labels_by_id[source_id]["path"] in skipped,
                        "measured_probability": fit_rows[source_id]["probability"],
                    }
                    for source_id in disagreements
                ],
            },
            "by_label": by_label,
        }
        sound_sent = len(by_label["sound"])
        contradictory_sent = len(by_label["contradictory"])
        record["population_arm"]["contradictory_recall"] = {
            "refused": len(refused_contradictory),
            "of": contradictory_sent,
            "rate": round(len(refused_contradictory) / contradictory_sent, 4),
            "measured_at_the_same_bar": fit_contradictory_refused,
        }
        record["population_arm"]["false_alarm_bound"] = {
            "bound": 0.05,
            "refused": len(sound_refused),
            "of": sound_sent,
            "rate": round(len(sound_refused) / sound_sent, 4),
            "met": len(sound_refused) * 20 <= sound_sent,
            "measured_at_the_same_bar": fit_sound_refused,
        }
        controls = [
            source for source in labels if "negative control" in str(source["kind"])
        ]
        record["population_arm"]["negative_controls"] = {
            "of": len(controls),
            "refused": [
                {
                    "id": source["id"],
                    "detail": skipped[source["path"]]["detail"],
                    "measured_probability": fit_rows[source["id"]]["probability"],
                }
                for source in controls
                if source["path"] in skipped
            ],
        }
        record["population_arm"]["wiring_ok"] = (
            record["population_arm"]["reasons"] == ["source_text_contradicts_itself"]
            and record["population_arm"]["refused_absent_from_batch"]
        )

        # Arm two: three paths through the whole pipeline.
        end_to_end = [
            {
                "path": f"{PLANT_IDS}/time_slice/profiles_1d/{suffix}",
                "description": description,
                "documentation": documentation,
                "declared_unit": unit,
            }
            for suffix, (description, documentation, unit) in {
                "planted_contradictory_time": (
                    "Time of the measurement, in seconds.",
                    "The sample time of this measurement, given in milliseconds.",
                    "s",
                ),
                "planted_sound_density": (
                    "Electron density on the flux surface.",
                    "The density of electrons, in m^-3.",
                    "m^-3",
                ),
                "planted_sound_restated_unit": (
                    "Electron temperature on the flux surface, in eV.",
                    "The temperature of the electrons, expressed in electron volts.",
                    "eV",
                ),
            }.items()
        ]
        plant(client, end_to_end, dd_version=current_dd)
        end_items = read_back(client, [item["path"] for item in end_to_end])
        end_kept, end_composed = run_pool(end_items)
        ends = {
            item["path"]: client.query(ENDS, path=item["path"]) for item in end_to_end
        }
        record["end_to_end_arm"] = {
            "kept_after_gate": sorted(end_composed),
            "paths": ends,
        }

        def accepted(path: str) -> bool:
            return any(
                "accepted" in (row.get("name_stages") or [])
                or "approved" in (row.get("name_stages") or [])
                for row in ends[path]
            )

        def refused(path: str) -> bool:
            return any(row.get("skip_reason") for row in ends[path])

        contradictory, sound, restated = (
            end_to_end[0]["path"],
            end_to_end[1]["path"],
            end_to_end[2]["path"],
        )
        record["end_to_end_arm"]["control"] = {
            "contradictory_ends_refused": refused(contradictory),
            "contradictory_removed_from_batch": contradictory not in end_kept,
            # The composer is the recording replacement, so what is measured is
            # which items reach it; no name is produced in either arm.
            "contradictory_has_no_accepted_name": not accepted(contradictory),
            "accepted_name_check": (
                "the composer is replaced at its boundary and produces no name; "
                "the reading is the composer's input"
            ),
            "sound_was_attempted": sound in end_kept,
            "sound_not_refused": not refused(sound),
            "restated_unit_not_refused": not refused(restated),
        }
        record["end_to_end_arm"]["ok"] = (
            refused(contradictory)
            and contradictory not in end_kept
            and not accepted(contradictory)
            and sound in end_kept
            and not refused(sound)
            and not refused(restated)
        )
    finally:
        record["finished_at"] = datetime.now(UTC).isoformat()
        if client is not None and pre_eids:
            created = {row["eid"] for row in client.query(ELEMENT_IDS)} - pre_eids
            record["planted_nodes_created"] = len(created)
            if created:
                client.query(DELETE, eids=sorted(created))
            record["nodes_after_removal"] = client.query(
                "MATCH (n) RETURN count(n) AS nodes"
            )[0]
            record["removed_to_pre_plant_state"] = (
                record["nodes_after_removal"]["nodes"]
                == record["counts_before_plant"]["nodes"]
            )
            record["planted_paths_remaining"] = client.query(
                "MATCH (n) WHERE n.id IN $paths RETURN n.id AS id",
                paths=[s["path"] for s in labels],
            )
        if client is not None:
            client.close()
        if proc is not None:
            temp_neo4j.stop_temp_neo4j(proc)
        if scratch.is_dir():
            size = subprocess.run(
                ["du", "-sh", str(scratch)], capture_output=True, text=True
            ).stdout.strip()
            print(f"removing scratch {size}", file=sys.stderr)
            shutil.rmtree(scratch, ignore_errors=True)
        Path(args.out).write_text(
            json.dumps(record, indent=1, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(
            json.dumps(
                {
                    "population_wiring_ok": record.get("population_arm", {}).get(
                        "wiring_ok"
                    ),
                    "contradictory_refused": record.get("population_arm", {}).get(
                        "contradictory_refused"
                    ),
                    "sound_refused": record.get("population_arm", {}).get(
                        "sound_refused"
                    ),
                    "false_alarm_bound_met": record.get("population_arm", {})
                    .get("false_alarm_bound", {})
                    .get("met"),
                    "negative_controls_refused": len(
                        record.get("population_arm", {})
                        .get("negative_controls", {})
                        .get("refused", [])
                    ),
                    "end_to_end_ok": record.get("end_to_end_arm", {}).get("ok"),
                    "removed_to_pre_plant_state": record.get(
                        "removed_to_pre_plant_state"
                    ),
                },
                indent=1,
            )
        )


if __name__ == "__main__":
    main()
