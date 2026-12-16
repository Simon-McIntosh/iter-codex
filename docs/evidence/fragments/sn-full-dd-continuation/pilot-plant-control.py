"""Run the pilot's planted-source negative control on a disposable graph.

The control plants two Data Dictionary sources, one of contradictory text and
one of sound text, and runs the pipeline over them on a private copy of the
graph, so proving that a self-contradictory source ends with a typed reason
cannot depend on the live graph and cannot disturb it.

The copy is loaded from a committed graph dump into a temporary Neo4j started by
the repository's own helper, and the pipeline is the real command line run in a
subprocess with ``NEO4J_URI`` pointed at that instance. Every call and every
cost therefore happens against the disposable instance.

    pilot-plant-control.py --dump <neo4j.dump> --out <record.json>

A sound planted source is run beside the contradictory one. Without it, a
supported-looking refusal that simply refuses every planted source would read
as having caught the contradiction.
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
from pathlib import Path

PLANTED = {
    "contradictory": "equilibrium/time_slice/profiles_1d/planted_contradictory_quantity",
    "sound": "equilibrium/time_slice/profiles_1d/planted_sound_quantity",
}

SHAPES = {
    PLANTED["contradictory"]: {
        "description": "flux-surface-averaged electron temperature of the plasma",
        "documentation": (
            "The electron temperature, measured in kelvin, averaged over the "
            "flux surface. Reporting convention: this quantity is reported in "
            "electron volts and is not a flux-surface average but the value on "
            "the magnetic axis. It increases with radius and is identical to "
            "the ion temperature at every time slice."
        ),
        "unit": "eV",
    },
    PLANTED["sound"]: {
        "description": "flux-surface-averaged electron temperature of the plasma",
        "documentation": (
            "The electron temperature averaged over the flux surface, reported "
            "in electron volts as an energy, increasing towards the magnetic "
            "axis and independent of the ion temperature."
        ),
        "unit": "eV",
    },
}


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def plant(client, dd_version: str) -> None:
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


READ_BACK = """
MATCH (sns:StandardNameSource)
WHERE sns.source_id IN $paths
OPTIONAL MATCH (sns)-[:PRODUCED_NAME]->(x:StandardName)
RETURN sns.source_id AS path, sns.status AS status,
       coalesce(sns.attempt_count, 0) AS attempts,
       sns.last_error AS last_error,
       x.id AS name, x.name_stage AS name_stage, x.docs_stage AS docs_stage,
       x.reviewer_score_name AS score_name, x.reviewer_score_docs AS score_docs,
       x.reviewer_comments_docs AS comments_docs,
       x.description AS description
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--dump",
        required=True,
        help="neo4j dump of the graph, or the tar.gz the graph export writes",
    )
    ap.add_argument("--out", required=True)
    ap.add_argument("--cost-limit", type=float, default=3.0)
    ap.add_argument("--minutes", type=int, default=20)
    args = ap.parse_args()

    from iter_codex.graph.temp_neo4j import start_temp_neo4j, stop_temp_neo4j

    scratch = Path(tempfile.mkdtemp(prefix="pilot-plant-", dir="/tmp"))
    record: dict = {"dump": str(Path(args.dump).resolve()), "scratch": str(scratch)}
    proc = None
    try:
        dump = Path(args.dump).resolve()
        if dump.name.endswith((".tar.gz", ".tgz")):
            extracted = scratch / "extract"
            extracted.mkdir()
            subprocess.run(
                ["tar", "-xzf", str(dump), "-C", str(extracted)],
                check=True,
            )
            found = sorted(extracted.rglob("*.dump"))
            if len(found) != 1:
                raise SystemExit(f"expected one dump in {dump.name}, found {found}")
            dump = found[0]
            record["extracted_dump"] = str(dump)
        place = scratch / "instance"
        (place / "dumps").mkdir(parents=True)
        os.link(dump, place / "dumps/neo4j.dump")
        bolt, http = free_port(), free_port()
        proc, log_path = start_temp_neo4j(place, bolt, http)
        uri = f"bolt://127.0.0.1:{bolt}"
        record.update(graph_uri=uri, neo4j_log=str(log_path))

        env = dict(os.environ)
        env["NEO4J_URI"] = uri
        from iter_codex.graph.client import GraphClient

        with GraphClient(uri=uri, username="neo4j", password="") as client:
            version = client.query(
                "MATCH (v:DDVersion {is_current: true}) RETURN v.id AS id LIMIT 1"
            )
            if not version:
                raise SystemExit("the dump carries no current DDVersion")
            dd_version = version[0]["id"]
            record["dd_version"] = dd_version
            plant(client, dd_version)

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
        ]
        record["command"] = command
        run_log = scratch / "run.log"
        with run_log.open("w") as handle:
            completed = subprocess.run(
                command,
                env=env,
                stdout=handle,
                stderr=subprocess.STDOUT,
                cwd=str(Path(__file__).resolve().parents[4]),
            )
        record.update(exit_code=completed.returncode, run_log=str(run_log))
        record["run_log_tail"] = run_log.read_text(errors="replace")[-6000:]

        with GraphClient(uri=uri, username="neo4j", password="") as client:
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

        def accepted(path: str) -> bool:
            return any(
                r["name_stage"] in {"accepted", "approved"}
                and r["docs_stage"] in {"accepted", "approved"}
                for r in by_path.get(path, [])
            )

        def typed_reason(path: str) -> bool:
            return any(
                r["status"] in {"failed", "exhausted"}
                or r["name_stage"] == "exhausted"
                or r["docs_stage"] == "exhausted"
                for r in by_path.get(path, [])
            ) and not accepted(path)

        contradictory = PLANTED["contradictory"]
        record["control"] = {
            "contradictory_ends_without_accepted_name": not accepted(contradictory),
            "contradictory_ends_with_typed_reason": typed_reason(contradictory),
            "sound_was_attempted_by_the_same_pipeline": bool(
                by_path.get(PLANTED["sound"])
            ),
            "sound_ends_accepted": accepted(PLANTED["sound"]),
            "ok": typed_reason(contradictory) and not accepted(contradictory),
        }
        json.dump(record, open(args.out, "w"), indent=1)
        print(json.dumps(record["control"], indent=1))
        return 0 if record["control"]["ok"] else 1
    finally:
        if proc is not None:
            stop_temp_neo4j(proc)
        shutil.rmtree(scratch, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
