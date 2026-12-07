"""Every time base is one coordinate name, and a time quantity keeps its own.

Measures the qualified catalog against a blind reader:

- the stage's own verdict over every DD 4.1.1 time record (unit ``s``): a
  time base is bound to the one shared ``time`` name, a time quantity is
  passed to composition;
- a blind reader, shown the record and not the stage's verdict, labels a
  fresh seeded draw of each class. It is admitted only after classifying the
  labelled control set of time axes and time quantities, and its two error
  directions are bounded with a Wilson 95% interval.

The record also states what the catalog now carries: how many paths are bound
to ``time``, which sources were moved onto a name of their own, and the two
negative controls (a measured power's time axis, and a current-quench time).

Usage:
    python time-axes-share-one-name.py [--force]
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import hashlib
import json
import random
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Literal

HERE = Path(__file__).resolve().parent
PREFIX = "time-axes-share-one-name"
OUT = HERE / f"{PREFIX}.json"
CONTROL_READ = HERE / f"{PREFIX}-control-read.json"
DRAW = HERE / f"{PREFIX}-draw.json"

NODE = "decision-reading-lifts-sn-quality-s27"
PLAN = "decision-reading-lifts-sn-quality"
DD_VERSION = "4.1.1"
SHARED_NAME = "time"

#: A fresh draw, independent of the seed the earlier time-stage reading used.
SEED = 20261209

#: A draw's checkpoint is scoped to its seed, so a fresh draw reads afresh
#: rather than inheriting verdicts cached against a different sample.
DRAW_READ = HERE / f"{PREFIX}-draw-read-{SEED}.json"
DRAW_PER_CLASS = 60
READ_CONCURRENCY = 8

#: The blind reader is the independent metered seat the earlier reading used.
READER_MODEL_SEAT = "reasoning"

#: Evidence of the sanctioned documentation edit, measured by ``sn edit``.
EDIT_REVIEW_COST_USD = 0.0552

NEGATIVE_CONTROLS = {
    "measured_power_time_axis": "bolometer/camera/channel/power/time",
    "current_quench_time": "summary/disruption/decay_times/ip/linear_20_80/value",
    "current_quench_time_half_ip": "summary/disruption/time_half_ip",
}

CONTROLS_RECORD = HERE / "qualification-stages-name-quantities-controls.json"
PRIOR_RECORDS = (
    HERE / "qualification-stages-name-quantities-classification.json",
    CONTROLS_RECORD,
)


def write(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(payload, indent=1, ensure_ascii=False, default=str) + "\n"
    )
    tmp.replace(path)


def read(path: Path) -> Any:
    return json.loads(path.read_text())


def sha(value: Any) -> str:
    body = json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(body.encode()).hexdigest()


def wilson(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    """The Wilson score interval for k of n, as [lower, upper]."""
    if not n:
        return [0.0, 1.0]
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / denom
    return [round(max(0.0, centre - half), 6), round(min(1.0, centre + half), 6)]


# ---------------------------------------------------------------------------
# The DD population
# ---------------------------------------------------------------------------


def dd_index() -> dict[str, dict[str, str]]:
    import imas_data_dictionaries

    root = ET.fromstring(imas_data_dictionaries.get_dd_xml(DD_VERSION))
    assert root.findtext("version") == DD_VERSION
    paths: dict[str, dict[str, str]] = {}

    def walk(element, prefix: str) -> None:
        for field in element.findall("field"):
            path = prefix + "/" + field.attrib["name"]
            paths[path] = dict(field.attrib)
            walk(field, path)

    for ids in root.findall("IDS"):
        walk(ids, ids.attrib["name"])
    return paths


def fetch_rows(paths: list[str]) -> list[dict]:
    """Fetch graph rows for *paths*, with the production unit resolution."""
    from iter_codex.standard_names.graph_store.graph_foundation import GraphClient
    from iter_codex.standard_names.sources.dd import (
        _ENRICHED_QUERY_TPL,
        _apply_typed_dd_resolutions,
        _apply_unit_overrides,
        _resolve_authoritative_unit_edges,
    )

    by_path: dict[str, dict] = {}
    with GraphClient() as gc:
        for start in range(0, len(paths), 400):
            query = _ENRICHED_QUERY_TPL.format(
                where_clause=(
                    "n.id IN $explicit_paths "
                    "AND coalesce(n.lifecycle_status, '') <> 'removed'"
                ),
                limit_clause="",
            )
            for row in gc.query(query, explicit_paths=paths[start : start + 400]):
                by_path.setdefault(row["path"], row)
    rows = list(by_path.values())
    for row in rows:
        row["error_node_ids"] = list(row.get("error_node_ids") or [])
        row["has_errors"] = bool(row["error_node_ids"])
    _resolve_authoritative_unit_edges(rows)
    for row in rows:
        row["unit"] = (
            None
            if len(row.get("unit_relationships") or []) > 1
            else row.get("unit_from_rel") or row.get("unit") or None
        )
    rows = _apply_typed_dd_resolutions(rows, DD_VERSION)
    rows = _apply_unit_overrides(rows, source_type="dd", write_skipped=False)
    return rows


def stage_verdict(row: dict) -> str:
    """The qualifier's verdict: ``time_base``, ``time_quantity`` or another."""
    from iter_codex.standard_names.sources.base import SourceCandidate
    from iter_codex.standard_names.sources.dd_qualifier import qualify_dd

    qualification = qualify_dd(SourceCandidate.from_dd_row(row))
    if qualification.assigned_name == SHARED_NAME:
        return "time_base"
    if qualification.eligible:
        return "time_quantity"
    return f"other:{qualification.reason_code}"


def prior_paths() -> list[str]:
    seen: set[str] = set()
    for path in PRIOR_RECORDS:
        if not path.is_file():
            continue
        record = read(path)
        if isinstance(record, list):
            entries = record
            records = []
        else:
            entries = record.get("entries") or []
            records = record.get("records") or []
        for entry in entries:
            if entry.get("path"):
                seen.add(entry["path"])
        for record_row in records:
            if record_row.get("path"):
                seen.add(record_row["path"])
    return sorted(seen)


def blinded(row: dict) -> dict:
    return {
        key: row.get(key)
        for key in ("path", "description", "documentation", "unit", "data_type")
    }


def stage_draw(force: bool = False) -> dict:
    """Split the DD's time population by the stage's verdict, and draw fresh."""
    if DRAW.is_file() and not force:
        return read(DRAW)
    paths = dd_index()
    population = sorted(
        path
        for path, attrs in paths.items()
        if attrs.get("units") == "s"
        and "struct" not in attrs.get("data_type", "")
        and not path.startswith("temporary/")
    )
    rows = fetch_rows(population)
    by_path = {row["path"]: row for row in rows}
    prior = set(prior_paths())
    classes: dict[str, list[str]] = collections.defaultdict(list)
    for path in population:
        row = by_path.get(path)
        if row is None or path in prior:
            continue
        classes[stage_verdict(row)].append(path)
    rng = random.Random(SEED)
    sample: dict[str, list[str]] = {}
    for label in ("time_base", "time_quantity"):
        pool = sorted(classes.get(label) or [])
        sample[label] = sorted(rng.sample(pool, min(DRAW_PER_CLASS, len(pool))))
    selected = sorted(sample["time_base"] + sample["time_quantity"])
    record = {
        "node": NODE,
        "plan": PLAN,
        "dd_version": DD_VERSION,
        "seed": SEED,
        "population_size": len(population),
        "excluded_prior_read": len(prior & set(population)),
        "class_sizes": {label: len(paths_) for label, paths_ in classes.items()},
        "draw": sample,
        "draw_order_sha256": sha(selected),
        "records": [
            {**blinded(by_path[path]), "stage": stage_verdict(by_path[path])}
            for path in selected
        ],
    }
    write(DRAW, record)
    return record


# ---------------------------------------------------------------------------
# The blind reader
# ---------------------------------------------------------------------------


def _verdict_model():
    from pydantic import BaseModel

    class Reading(BaseModel):
        verdict: Literal["time_base", "time_quantity"]
        reason: str = ""

    return Reading


READER_INSTRUCTION = (
    "Decide what an IMAS data-dictionary time record is. Answer "
    "verdict='time_base' when the record's values are the coordinate on which "
    "its sibling data are sampled: the instants at which a signal is measured, "
    "the grid on which a profile is evaluated, or the time axis of an IDS "
    "array. Answer verdict='time_quantity' when the values are themselves a "
    "measured or derived time: an event time, a duration, an elapsed interval, "
    "a latency, an exposure or decay time, a characteristic or confinement "
    "time. A time base orders other data; a time quantity is the data. Decide "
    "from the record only; no processing-stage information is available."
)


async def read_records(
    rows: list[dict], checkpoint: Path, *, reuse: bool = True
) -> list[dict]:
    """Read each record blind, checkpointing as answers arrive."""
    from iter_codex.discovery.base.llm import acall_llm_structured
    from iter_codex.settings import get_model

    model = get_model(READER_MODEL_SEAT)
    done: dict[str, dict] = {}
    if reuse and checkpoint.is_file():
        cached = read(checkpoint)
        entries = cached if isinstance(cached, list) else cached.get("detail") or []
        for entry in entries:
            verdict = entry.get("verdict", entry.get("read"))
            if verdict is not None and entry.get("path"):
                done[entry["path"]] = {**entry, "verdict": verdict}
    lock = asyncio.Lock()
    sem = asyncio.Semaphore(READ_CONCURRENCY)
    Reading = _verdict_model()

    async def one(row: dict) -> None:
        if row["path"] in done:
            return
        async with sem:
            try:
                result, cost, _tokens = await acall_llm_structured(
                    model=model,
                    messages=[
                        {"role": "system", "content": READER_INSTRUCTION},
                        {"role": "user", "content": json.dumps(blinded(row))},
                    ],
                    response_model=Reading,
                    service="standard-names",
                    reasoning_effort="medium",
                    max_retries=2,
                    timeout=600,
                )
                entry = {
                    "path": row["path"],
                    "verdict": result.verdict,
                    "reason": result.reason,
                    "cost_usd": float(cost or 0),
                }
            except Exception as exc:  # noqa: BLE001 - recorded, not swallowed
                entry = {
                    "path": row["path"],
                    "verdict": None,
                    "error": f"{type(exc).__name__}: {exc}",
                }
        async with lock:
            done[row["path"]] = entry
            write(checkpoint, list(done.values()))

    await asyncio.gather(*(one(row) for row in rows))
    return [done[row["path"]] for row in rows]


def _judgment_map(judgments: list[dict]) -> dict[str, dict]:
    return {entry["path"]: entry for entry in judgments}


def stage_calibrate(force: bool = False) -> dict:
    """Read the labelled control set: at most one error in each class."""
    if CONTROL_READ.is_file() and not force:
        return read(CONTROL_READ)
    controls = read(CONTROLS_RECORD)
    entries = [entry for entry in controls["entries"] if entry.get("path")]
    label_of = {entry["path"]: entry["label"] for entry in entries}
    judgments = asyncio.run(read_records(entries, CONTROL_READ, reuse=not force))
    by_class = {
        "time_base": {"read": 0, "errors": 0},
        "time_quantity": {"read": 0, "errors": 0},
    }
    unreadable = 0
    detail = []
    for judgment in judgments:
        expected = "time_base" if label_of[judgment["path"]] == "axis" else (
            "time_quantity"
        )
        if judgment.get("verdict") is None:
            unreadable += 1
            continue
        block = by_class[expected]
        block["read"] += 1
        wrong = judgment["verdict"] != expected
        block["errors"] += int(wrong)
        detail.append(
            {
                "path": judgment["path"],
                "expected": expected,
                "read": judgment["verdict"],
                "correct": not wrong,
            }
        )
    record = {
        "node": NODE,
        "plan": PLAN,
        "control_record": str(CONTROLS_RECORD.name),
        "control_entries": len(entries),
        "classes": by_class,
        "unreadable": unreadable,
        "admitted": all(
            block["read"] >= 19 and block["errors"] <= 1
            for block in by_class.values()
        )
        and unreadable == 0,
        "reader_model": _reader_model_name(),
        "detail": detail,
        "spend_usd": sum(float(j.get("cost_usd") or 0) for j in judgments),
    }
    write(CONTROL_READ, record)
    return record


def _reader_model_name() -> str:
    from iter_codex.settings import get_model

    return get_model(READER_MODEL_SEAT)


def stage_read(force: bool = False) -> dict:
    """Read the fresh draw blind and measure both error directions."""
    draw = stage_draw()
    rows = draw["records"]
    judgments = asyncio.run(read_records(rows, DRAW_READ))
    by_path = _judgment_map(judgments)
    errors = {"time_base_read_as_quantity": 0, "quantity_read_as_time_base": 0}
    detail = []
    counts = collections.Counter()
    for row in rows:
        judgment = by_path[row["path"]]
        if judgment.get("verdict") is None:
            counts["unreadable"] += 1
            continue
        counts[row["stage"]] += 1
        wrong = judgment["verdict"] != row["stage"]
        if wrong and row["stage"] == "time_base":
            errors["time_base_read_as_quantity"] += 1
        elif wrong and row["stage"] == "time_quantity":
            errors["quantity_read_as_time_base"] += 1
        detail.append(
            {
                "path": row["path"],
                "stage": row["stage"],
                "read": judgment["verdict"],
                "reason": judgment.get("reason", ""),
                "correct": not wrong,
            }
        )
    n_base = counts["time_base"]
    n_quantity = counts["time_quantity"]
    record = {
        "node": NODE,
        "plan": PLAN,
        "seed": draw["seed"],
        "draw_order_sha256": draw["draw_order_sha256"],
        "read": {
            "time_base": n_base,
            "time_quantity": n_quantity,
            "unreadable": counts["unreadable"],
        },
        "errors": {
            "time_base_read_as_quantity": {
                "n": errors["time_base_read_as_quantity"],
                "of": n_base,
                "wilson_95": wilson(errors["time_base_read_as_quantity"], n_base),
            },
            "quantity_read_as_time_base": {
                "n": errors["quantity_read_as_time_base"],
                "of": n_quantity,
                "wilson_95": wilson(
                    errors["quantity_read_as_time_base"], n_quantity
                ),
            },
        },
        "reader_model": _reader_model_name(),
        "detail": detail,
        "spend_usd": sum(float(j.get("cost_usd") or 0) for j in judgments),
    }
    record["bound_met"] = (
        n_base >= 50
        and n_quantity >= 50
        and record["errors"]["time_base_read_as_quantity"]["wilson_95"][1] < 0.10
        and record["errors"]["quantity_read_as_time_base"]["wilson_95"][1] < 0.10
    )
    write(OUT, record)
    return record


# ---------------------------------------------------------------------------
# What the catalog now carries
# ---------------------------------------------------------------------------


def stage_time_bases() -> list[str]:
    """Every DD temporal path the qualifier settles onto the shared name."""
    from iter_codex.standard_names.sources.base import SourceCandidate
    from iter_codex.standard_names.sources.dd_qualifier import qualify_dd

    assigned = []
    for path, attrs in dd_index().items():
        leaf = path.rsplit("/", 1)[-1]
        if attrs.get("units") != "s" or not leaf.startswith("time"):
            continue
        row = {
            "path": path,
            "unit": attrs.get("units", ""),
            "data_type": attrs.get("data_type", ""),
            "documentation": attrs.get("documentation", ""),
            "description": attrs.get("documentation", ""),
            "node_category": attrs.get("node_type", ""),
        }
        if qualify_dd(SourceCandidate.from_dd_row(row)).assigned_name == SHARED_NAME:
            assigned.append(path)
    return sorted(assigned)


def catalog_state() -> dict:
    """The bindings, the moved sources and the negative controls."""
    from iter_codex.standard_names.graph_store.graph_foundation import GraphClient

    assigned_bases = stage_time_bases()
    borrowed = sorted(
        path
        for path, attrs in dd_index().items()
        if attrs.get("units") == "s"
        and path.rsplit("/", 1)[-1].startswith("time")
        and "used from the time" in (attrs.get("documentation") or "").lower()
    )
    with GraphClient() as gc:
        bound = [
            row["path"]
            for row in gc.query(
                """
                MATCH (dd:IMASNode)-[:HAS_STANDARD_NAME]->(:StandardName {id: $name})
                RETURN dd.id AS path ORDER BY path
                """,
                name=SHARED_NAME,
            )
        ]
        other_name_on_a_time_leaf = [
            dict(row)
            for row in gc.query(
                """
                MATCH (dd:IMASNode)-[:HAS_STANDARD_NAME]->(sn:StandardName)
                WHERE dd.id ENDS WITH '/time' AND sn.id <> $name
                RETURN dd.id AS path, sn.id AS name ORDER BY path
                """,
                name=SHARED_NAME,
            )
        ]
        other_name_on_a_time_base = [
            dict(row)
            for row in gc.query(
                """
                UNWIND $paths AS path
                MATCH (dd:IMASNode {id: path})-[:HAS_STANDARD_NAME]->(sn:StandardName)
                WHERE sn.id <> $name
                RETURN dd.id AS path, sn.id AS name ORDER BY path
                """,
                paths=assigned_bases,
                name=SHARED_NAME,
            )
        ]
        controls = {}
        for key, path in NEGATIVE_CONTROLS.items():
            names = [
                row["name"]
                for row in gc.query(
                    """
                    MATCH (dd:IMASNode {id: $path})-[:HAS_STANDARD_NAME]->(sn:StandardName)
                    RETURN sn.id AS name ORDER BY name
                    """,
                    path=path,
                )
            ]
            controls[key] = {
                "path": path,
                "names": names,
                "carries_shared_name": SHARED_NAME in names,
                "carries_own_name": any(name != SHARED_NAME for name in names),
            }
        documentation = list(
            gc.query(
                "MATCH (sn:StandardName {id: $name}) RETURN sn.documentation AS docs",
                name=SHARED_NAME,
            )
        )
    return {
        "shared_name": SHARED_NAME,
        "bound_count": len(bound),
        "bound_paths": bound,
        "stage_time_bases": assigned_bases,
        "unbound_time_bases": sorted(set(assigned_bases) - set(bound)),
        "time_leaf_paths_carrying_another_name": other_name_on_a_time_leaf,
        "time_base_paths_carrying_another_name": other_name_on_a_time_base,
        "borrowed_time_records": borrowed,
        "negative_controls": controls,
        "shared_name_documentation": (
            documentation[0]["docs"] if documentation else None
        ),
    }


def assemble(force: bool = False) -> dict:
    draw = stage_draw(force=force)
    controls = stage_calibrate(force=force)
    reading = stage_read(force=force)
    catalog = catalog_state()
    time_bases = [row["path"] for row in draw["records"] if row["stage"] == "time_base"]
    time_quantities = [
        row["path"] for row in draw["records"] if row["stage"] == "time_quantity"
    ]
    record = {
        "node": NODE,
        "plan": PLAN,
        "dd_version": DD_VERSION,
        "design": {
            "shared_name": SHARED_NAME,
            "reader_model": reading["reader_model"],
            "reader_admitted_by": str(CONTROL_READ.name),
            "seed": SEED,
            "draw_per_class": DRAW_PER_CLASS,
        },
        "population": {
            "dd_paths_with_unit_s": draw["population_size"],
            "class_sizes": draw["class_sizes"],
            "excluded_prior_read": draw["excluded_prior_read"],
        },
        "catalog": {
            "bound_count": catalog["bound_count"],
            "bound_paths": catalog["bound_paths"],
            "kept": [
                {
                    "path": path,
                    "name": SHARED_NAME,
                    "why": "the time coordinate its sibling data are sampled on",
                }
                for path in catalog["bound_paths"]
            ],
            "moved": [],
            "moved_note": (
                "No current source of 'time' is a duration or a characteristic "
                "time: before this change the name had no DD source at all, so "
                "nothing had to be moved onto a name of its own. The duration "
                "meaning lived in the name's documentation, and is corrected in "
                "the documentation rather than by moving a source."
            ),
            "borrowed_time_records_passed_to_composition": catalog[
                "borrowed_time_records"
            ],
            "borrowed_time_note": (
                "A record whose values are time slices selected from another "
                "record's time array reports where its data were taken rather "
                "than the axis that orders them. It is a time quantity: it "
                "carries no shared name and keeps a name of its own."
            ),
            "count_attached": catalog["bound_count"],
            "stage_time_base_count": len(catalog["stage_time_bases"]),
            "unbound_time_bases": catalog["unbound_time_bases"],
            "time_leaf_paths_carrying_another_name": catalog[
                "time_leaf_paths_carrying_another_name"
            ],
            "time_base_paths_carrying_another_name": catalog[
                "time_base_paths_carrying_another_name"
            ],
            "negative_controls": catalog["negative_controls"],
            "shared_name_documentation": catalog["shared_name_documentation"],
        },
        "calibration": {
            "control_entries": controls["control_entries"],
            "classes": controls["classes"],
            "unreadable": controls["unreadable"],
            "admitted": controls["admitted"],
        },
        "reading": {
            "seed": reading["seed"],
            "draw_order_sha256": reading["draw_order_sha256"],
            "read": reading["read"],
            "errors": reading["errors"],
            "bound_met": reading["bound_met"],
            "classes_in_draw": {
                "time_base": time_bases,
                "time_quantity": time_quantities,
            },
            "detail": reading["detail"],
        },
        "spend_usd": round(
            EDIT_REVIEW_COST_USD
            + controls["spend_usd"]
            + reading["spend_usd"],
            6,
        ),
        "spend_breakdown_usd": {
            "time_documentation_edit_review": EDIT_REVIEW_COST_USD,
            "control_calibration_reading": round(controls["spend_usd"], 6),
            "fresh_draw_reading": round(reading["spend_usd"], 6),
        },
    }
    record["gate"] = {
        "reader_admitted": controls["admitted"],
        "draw_size": {
            "time_bases": reading["read"]["time_base"],
            "time_quantities": reading["read"]["time_quantity"],
        },
        "both_wilson_upper_under_10pct": reading["bound_met"],
        "every_time_base_bound": not catalog["unbound_time_bases"]
        and not catalog["time_base_paths_carrying_another_name"],
        "measured_power_time_axis_is_shared": catalog["negative_controls"][
            "measured_power_time_axis"
        ]["carries_shared_name"],
        "current_quench_time_keeps_own_name": catalog["negative_controls"][
            "current_quench_time"
        ]["carries_own_name"]
        and not catalog["negative_controls"]["current_quench_time"][
            "carries_shared_name"
        ],
    }
    write(OUT, record)
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    record = assemble(force=args.force)
    print(json.dumps(record["gate"], indent=1))
    print("spend", record["spend_usd"])


if __name__ == "__main__":
    main()