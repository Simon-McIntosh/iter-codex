"""Measure whether the qualification stages still drop nameable quantities.

The three qualification stages left for a ruling are repaired: a /process/
slot, a local coordinate-frame component and a nested time array are no longer
dropped wholesale. The time stage keeps dropping a nested time array that is
the time base of its sibling data and passes a physical time or duration.

Stages, each resumable and written to its own artifact:

draw          the unnamed DD 4.1.1 pool, minus every path read before, drawn
              whole under a recorded seed, plus one planted control
classify      every drawn path under the pre-repair and the repaired stages
controls      a labelled control set of time axes and time quantities
read          blind readings of the drops each stage still makes, in rounds
compose       production composition of every newly passed path and of a
              matched sample of already passed paths
names         blind rule reading of the composed names, one pass, rule breaks
              compared between the two groups
report        the final record.

Nothing here writes to the graph.
"""

from __future__ import annotations

import asyncio
import collections
import hashlib
import json
import os
import random
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

HERE = Path(__file__).parent
PREFIX = "qualification-stages-name-quantities"
PLAN = "decision-reading-lifts-sn-quality"
NODE = "decision-reading-lifts-sn-quality-s24"
DD_VERSION = "4.1.1"
DRAW_SEED = 20261206
READ_SEED = 20261207
CONTROL_SEED = 20261208
COMPOSE_SEED = 20261209
COMPOSE_BATCH = 20
READ_CONCURRENCY = 16
PRIOR_CANDIDATES = (
    HERE / "decision-reading-lifts-sn-quality-s17-batch.json",
    Path(
        "/home/ITER/mcintos/Code/imas-codex/docs/evidence/fragments/"
        "decision-reading-lifts-sn-quality/"
        "decision-reading-lifts-sn-quality-s17-batch.json"
    ),
)
PLANTED_CONTROL = "bolometer/camera/channel/power/time"
READ_VERSION_SEED = 20261210
READ_VERSION_SAMPLE = 40
TIME_RULE_VERSION = "phrase-on-word-boundaries with an axis-marker veto"

# Labelled axes whose documentation carries a duration or window word inside a
# description of a time base. Each must stay dropped: the word names how long
# the axis spans, not a measurement made along it.
ADVERSARIAL_AXES: tuple[dict[str, str], ...] = (
    {
        "path": "thomson_scattering/channel/line_of_sight/time",
        "description": "Time base for the line-of-sight measurement.",
        "documentation": "Time base over the discharge duration",
    },
    {
        "path": "spectrometer_visible/channel/line_of_sight/time",
        "description": "Time base for the line-of-sight geometry.",
        "documentation": "Time of the acquisition window",
    },
    {
        "path": "interferometer/channel/line_of_sight/time",
        "description": "Time base for the interferometer channel.",
        "documentation": "Time axis spanning the pulse duration",
    },
    {
        "path": "bolometer/filter_foil/time",
        "description": "Time base for the foil measurement.",
        "documentation": "Time interval sampled during the discharge duration",
    },
    {
        "path": "mse/channel/spectral_window/time",
        "description": "Time base for the spectral window.",
        "documentation": "Time coordinates stored for the whole discharge duration",
    },
)
CONTROL_AXIS_LEAF = "time"
CONTROL_QUANTITY_LEAF_RE = re.compile(
    r"(?:duration|tau|time_constant|rise_time|fall_time|decay_time|transit_time"
    r"|sweep_time|delay|period|_time)$"
)

POOL_QUERY = """
MATCH (n:IMASNode)-[:IN_IDS]->(ids:IDS)
WHERE n.node_category IN $categories
  AND n.description IS NOT NULL
  AND n.description <> ''
  AND ids.id <> 'core_instant_changes'
  AND NOT (n.data_type IN ['STRUCTURE', 'STRUCT_ARRAY'])
  AND NOT EXISTS { (n)-[:HAS_STANDARD_NAME]->(:StandardName) }
RETURN n.id AS path
"""


def local_reader_enabled() -> bool:
    """The local reader runs only when the local lane is serving."""
    return os.environ.get("LOCAL_READER", "0") == "1"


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


def dd_children(paths: dict[str, dict[str, str]]) -> dict[str, list[str]]:
    children: dict[str, list[str]] = collections.defaultdict(list)
    for path in paths:
        children[path.rsplit("/", 1)[0]].append(path)
    return children


def prior_paths() -> tuple[Path, list[str]]:
    path = next(p for p in PRIOR_CANDIDATES if p.is_file())
    return path, sorted(json.loads(path.read_text())["paths"])


def fetch_rows(gc, paths: list[str]) -> list[dict]:
    """Fetch enriched graph rows, one per path, with production unit handling."""
    from iter_codex.standard_names.sources.dd import (
        _ENRICHED_QUERY_TPL,
        _apply_typed_dd_resolutions,
        _apply_unit_overrides,
        _resolve_authoritative_unit_edges,
    )

    by_path: dict[str, dict] = {}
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


def row_record(row: dict) -> dict:
    return {
        key: row.get(key)
        for key in (
            "path",
            "description",
            "documentation",
            "unit",
            "data_type",
            "parent_path",
            "parent_description",
            "parent_type",
            "ndim",
            "node_category",
        )
    }


def old_qualification(candidate) -> Any:
    """The pre-repair qualifier, replicated from the base revision."""
    from iter_codex.core.node_categories import SN_SOURCE_CATEGORIES
    from iter_codex.standard_names.sources.base import ELIGIBLE, not_physical, skip
    from iter_codex.standard_names.sources.dd_qualifier import (
        _ERROR_SUFFIXES,
        _GGD_PHYSICAL_LEAVES,
        _PLACEHOLDER_RE,
        _is_configuration_flag,
        _is_unparseable_unit,
    )

    if candidate.metadata.get("node_category", "") not in SN_SOURCE_CATEGORIES:
        return not_physical("node_category_ineligible", "")
    if candidate.value_type and candidate.value_type.startswith("STR_"):
        return skip("string_data_type", "")
    if candidate.metadata.get("ids_name", "") == "core_instant_changes":
        return skip("duplicate_ids", "")
    path = candidate.source_id
    if any(suffix in path for suffix in _ERROR_SUFFIXES):
        return skip("error_companion_field", "")
    leaf = path.rsplit("/", 1)[-1] if "/" in path else path
    if _PLACEHOLDER_RE.match(leaf):
        return skip("placeholder_container", "")
    hierarchy = candidate.hierarchy
    if any(segment == "process" for segment in hierarchy):
        return skip("configurable_meaning", "")
    if candidate.unit == "mixed":
        return skip("dd_unit_mixed_non_standard", "")
    if candidate.unit and _is_unparseable_unit(candidate.unit):
        return skip("dd_unit_unresolvable", "")
    if (
        leaf == "time"
        and len(hierarchy) >= 3
        and candidate.metadata.get("node_category") == "coordinate"
    ):
        return skip("temporal_coordinate", "")
    if any(
        segment in ("x1_unit_vector", "x2_unit_vector", "x3_unit_vector")
        for segment in hierarchy
    ):
        return skip("local_coordinate_frame", "")
    if "grid_ggd" in hierarchy and leaf not in _GGD_PHYSICAL_LEAVES:
        return skip("ggd_structural_metadata", "")
    if "ggd" in hierarchy and leaf in ("grid_index", "grid_subset_index"):
        return skip("ggd_structural_metadata", "")
    if _is_configuration_flag(candidate):
        return not_physical("configuration_flag", "")
    return ELIGIBLE


def qualification_key(qualification: Any) -> str:
    return "eligible" if qualification.eligible else qualification.reason_code


def stage_draw(force: bool = False) -> dict:
    """The unnamed dictionary pool, minus every path read before, drawn whole."""
    from iter_codex.core.node_categories import SN_SOURCE_CATEGORIES
    from iter_codex.graph.client import GraphClient

    out = HERE / f"{PREFIX}-draw.json"
    if out.is_file() and not force:
        return read(out)
    pool = sorted(
        {
            str(row["path"])
            for row in GraphClient().query(
                POOL_QUERY, categories=sorted(SN_SOURCE_CATEGORIES)
            )
            if row.get("path")
        }
    )
    prior_source, prior = prior_paths()
    prior_set = set(prior)
    paths = dd_index()
    present = [path for path in pool if path in paths]
    fresh = [path for path in present if path not in prior_set]
    permutation = list(fresh)
    random.Random(DRAW_SEED).shuffle(permutation)
    assert PLANTED_CONTROL in permutation, "planted control must be in the draw"
    record = {
        "node": NODE,
        "plan": PLAN,
        "dd_version": DD_VERSION,
        "draw_seed": DRAW_SEED,
        "pool_size": len(pool),
        "pool_in_dictionary": len(present),
        "read_before_size": len(prior),
        "read_before_source": str(prior_source),
        "fresh_pool_size": len(fresh),
        "draw_size": len(permutation),
        "draw_order_sha256": sha(permutation),
        "pool_query": POOL_QUERY,
        "planted_control": {
            "path": PLANTED_CONTROL,
            "label": "pure time axis: the time child of a time-dependent array",
        },
        "paths": permutation,
    }
    write(out, record)
    return record


def stage_classify(force: bool = False) -> dict:
    """Classify every drawn path under the pre-repair and repaired stages."""
    from iter_codex.graph.client import GraphClient
    from iter_codex.standard_names.sources.base import SourceCandidate
    from iter_codex.standard_names.sources.dd_qualifier import qualify_dd

    out = HERE / f"{PREFIX}-classification.json"
    if out.is_file() and not force:
        return read(out)
    draw = stage_draw()
    paths = list(draw["paths"]) + [PLANTED_CONTROL]
    rows = fetch_rows(GraphClient(), paths)
    old_counts: collections.Counter = collections.Counter()
    new_counts: collections.Counter = collections.Counter()
    newly_passed: collections.Counter = collections.Counter()
    records = []
    for row in rows:
        candidate = SourceCandidate.from_dd_row(row)
        before = qualification_key(old_qualification(candidate))
        after = qualification_key(qualify_dd(candidate))
        old_counts[before] += 1
        new_counts[after] += 1
        if (
            before
            in (
                "configurable_meaning",
                "local_coordinate_frame",
                "temporal_coordinate",
            )
            and after == "eligible"
        ):
            newly_passed[before] += 1
        records.append({**row_record(row), "before": before, "after": after})
    stages = ("temporal_coordinate", "local_coordinate_frame", "configurable_meaning")
    record = {
        "node": NODE,
        "plan": PLAN,
        "dd_version": DD_VERSION,
        "time_rule_version": TIME_RULE_VERSION,
        "movements": {
            f"{before}->{after}": count
            for (before, after), count in collections.Counter(
                (record["before"], record["after"]) for record in records
            ).items()
            if before != after
        },
        "draw_order_sha256": draw["draw_order_sha256"],
        "paths_classified": len(records),
        "before_counts": dict(old_counts),
        "after_counts": dict(new_counts),
        "newly_passed": dict(newly_passed),
        "stage_drops_after": {
            stage: sum(1 for r in records if r["after"] == stage) for stage in stages
        },
        "still_dropped": {
            stage: [r["path"] for r in records if r["after"] == stage]
            for stage in stages
        },
        "planted_control": next(
            record for record in records if record["path"] == PLANTED_CONTROL
        ),
        "records": records,
    }
    write(out, record)
    return record


def _control_pools(paths: dict[str, dict[str, str]]) -> tuple[list[str], list[str]]:
    from iter_codex.standard_names.sources.dd_qualifier import _ERROR_SUFFIXES

    axes = [
        path
        for path, attrs in paths.items()
        if attrs.get("name") == CONTROL_AXIS_LEAF
        and re.search(r"_[1-6]D$", attrs.get("data_type", ""))
        and len(path.split("/")) >= 3
        and attrs.get("units") == "s"
        and not path.startswith("temporary/")
        and not any(suffix in path for suffix in _ERROR_SUFFIXES)
    ]
    quantities = [
        path
        for path, attrs in paths.items()
        if attrs.get("units") == "s"
        and "struct" not in attrs.get("data_type", "")
        and attrs.get("name") != CONTROL_AXIS_LEAF
        and CONTROL_QUANTITY_LEAF_RE.search(attrs.get("name", ""))
        and not path.startswith("temporary/")
        and not any(suffix in path for suffix in _ERROR_SUFFIXES)
    ]
    # A documented event time that is still leaf-named "time" belongs in the
    # quantity class; it is the case the time filter must let through.
    quantities.extend(
        path
        for path, attrs in paths.items()
        if attrs.get("name") == CONTROL_AXIS_LEAF
        and attrs.get("units") == "s"
        and "struct" not in attrs.get("data_type", "")
        and re.search(
            r"time of|duration|elapsed",
            (attrs.get("documentation") or "").lower(),
        )
    )
    return sorted(set(axes)), sorted(set(quantities))


def stage_controls(force: bool = False) -> dict:
    """A labelled control set of pure time axes and time quantities."""
    from iter_codex.graph.client import GraphClient
    from iter_codex.standard_names.sources.base import SourceCandidate
    from iter_codex.standard_names.sources.dd_qualifier import qualify_dd

    out = HERE / f"{PREFIX}-controls.json"
    if out.is_file() and not force:
        return read(out)
    paths = dd_index()
    axis_pool, quantity_pool = _control_pools(paths)
    # A time axis reaches the time stage only when the graph categories it as a
    # coordinate, so the labelled axis class is filtered on that property, which
    # is independent of every stage under test.
    candidates = axis_pool + quantity_pool
    candidate_rows = fetch_rows(GraphClient(), candidates)
    category_of = {row["path"]: row.get("node_category") for row in candidate_rows}
    axis_pool = [p for p in axis_pool if category_of.get(p) == "coordinate"]
    rng = random.Random(CONTROL_SEED)
    axis_sample = rng.sample(axis_pool, min(20, len(axis_pool)))
    quantity_sample = sorted(rng.sample(quantity_pool, min(20, len(quantity_pool))))
    sample = axis_sample + quantity_sample
    rows = fetch_rows(GraphClient(), sample)
    by_path = {row["path"]: row for row in rows}
    entries = []
    for spec in ADVERSARIAL_AXES:
        candidate = SourceCandidate.from_dd_row(
            {**spec, "data_type": "FLT_1D", "unit": "s", "node_category": "coordinate"}
        )
        after = qualification_key(qualify_dd(candidate))
        before = qualification_key(old_qualification(candidate))
        entries.append(
            {
                **spec,
                "label": "axis",
                "adversarial": True,
                "unit": "s",
                "data_type": "FLT_1D",
                "before": before,
                "after": after,
                "correct": after == "temporal_coordinate",
            }
        )
    for label, selection in (("axis", axis_sample), ("quantity", quantity_sample)):
        for path in selection:
            row = by_path.get(path)
            if row is None:
                entries.append({"path": path, "label": label, "missing": True})
                continue
            after = qualification_key(qualify_dd(SourceCandidate.from_dd_row(row)))
            before = qualification_key(
                old_qualification(SourceCandidate.from_dd_row(row))
            )
            correct = (
                after == "temporal_coordinate"
                if label == "axis"
                else after == "eligible"
            )
            entries.append(
                {
                    "path": path,
                    "label": label,
                    "description": row.get("description"),
                    "documentation": row.get("documentation"),
                    "unit": row.get("unit"),
                    "data_type": row.get("data_type"),
                    "before": before,
                    "after": after,
                    "correct": correct,
                }
            )
    errors = collections.Counter(
        entry["label"] for entry in entries if not entry.get("correct")
    )
    counts = collections.Counter(entry["label"] for entry in entries)
    # The same labelled set measures each blind reader, so reader competence is
    # demonstrated on records whose class is known rather than assumed.
    blinded = [
        {
            "path": entry["path"],
            **{
                key: entry.get(key)
                for key in ("description", "documentation", "unit", "data_type")
            },
        }
        for entry in entries
        if not entry.get("missing")
    ]
    label_of = {entry["path"]: entry["label"] for entry in entries}
    metered = asyncio.run(
        _read_metered(blinded, HERE / f"{PREFIX}-control-read-metered.json")
    )
    local = (
        asyncio.run(_read_local(blinded, HERE / f"{PREFIX}-control-read-local.json"))
        if local_reader_enabled()
        else []
    )
    decider = asyncio.run(
        _read_decider(blinded, HERE / f"{PREFIX}-control-read-decider.json")
    )

    def reader_errors(judgments: list[dict], key: str) -> dict:
        by_class = {
            "axis": {"read": 0, "errors": 0},
            "quantity": {"read": 0, "errors": 0},
        }
        unreadable = 0
        for judgment in judgments:
            label = label_of[judgment["path"]]
            if judgment.get(key) is None:
                unreadable += 1
                continue
            by_class[label]["read"] += 1
            got = "quantity" if judgment[key] else "axis"
            if got != label:
                by_class[label]["errors"] += 1
        return {"classes": by_class, "unreadable": unreadable}

    readers = {
        "metered": reader_errors(metered, "quantity"),
        "decider": reader_errors(decider, "nameable"),
    }
    if local_reader_enabled():
        readers["local"] = reader_errors(local, "quantity")
    for reader in readers.values():
        reader["within_bound"] = all(
            block["read"] >= 19 and block["errors"] <= 1
            for block in reader["classes"].values()
        )
    record = {
        "node": NODE,
        "plan": PLAN,
        "dd_version": DD_VERSION,
        "seed": CONTROL_SEED,
        "axis_pool_size": len(axis_pool),
        "quantity_pool_size": len(quantity_pool),
        "sampled": dict(counts),
        "errors": dict(errors),
        "bound_met": all(errors[label] <= 1 for label in ("axis", "quantity")),
        "reader_rules": (
            "each blind reader is measured on this labelled set; a reader that "
            "does not classify at least 19 of 20 records in both classes is not "
            "used as a reader, and its share is reported as an uncontrolled "
            "sensitivity only. Where more than one reader qualifies, the "
            "independent metered reader is primary, then the whole-rule decision "
            "seat, then the local compose seat"
        ),
        "readers": readers,
        "judgments": {"metered": metered, "local": local, "decider": decider},
        "entries": entries,
    }
    write(out, record)
    return record


def _blind_question() -> dict:
    return {
        "nameable": {
            "type": "noul",
            "instructions": (
                "Does this record carry a physical quantity a standard name "
                "should state? Answer the probability of yes. Physical "
                "quantities include engineering geometry, durations, counts, "
                "dimensionless physical parameters, and plasma observables. "
                "Exclude identifiers, topology bookkeeping, generic "
                "configurable slots with no determinate physical meaning, and "
                "axes used only to index data. Decide from the definition and "
                "context, not merely the spelling. No dropping-stage "
                "information is available."
            ),
        }
    }


async def _read_decider(rows: list[dict], checkpoint: Path) -> list[dict]:
    """The whole-rule decision seat reads each bare record against a 0.5 bar."""
    from iter_codex.discovery.base.llm import acall_decisions
    from iter_codex.settings import get_model

    done: dict[str, dict] = {}
    if checkpoint.is_file():
        for entry in read(checkpoint):
            done[entry["path"]] = entry
    question = _blind_question()
    model = get_model("sn-name-reading-whole-rule")
    lock = asyncio.Lock()
    sem = asyncio.Semaphore(8)

    async def one(row: dict) -> None:
        if row["path"] in done:
            return
        packet = {
            key: row.get(key)
            for key in ("path", "description", "documentation", "unit", "data_type")
        }
        async with sem:
            answers, cost = await acall_decisions(
                model,
                {"record": json.dumps(packet)},
                question,
                service="standard-names",
            )
        probability = answers["nameable"]["noul"]
        async with lock:
            done[row["path"]] = {
                "path": row["path"],
                "probability_nameable": probability,
                "nameable": probability >= 0.5,
                "cost_usd": float(cost or 0),
            }
            write(checkpoint, list(done.values()))

    await asyncio.gather(*(one(row) for row in rows))
    return [done[row["path"]] for row in rows]


async def _read_verdict(rows: list[dict], checkpoint: Path, model: str) -> list[dict]:
    """One blind reader: quantity against axis-or-metadata, a stated verdict."""
    from typing import Literal as L

    from pydantic import BaseModel

    from iter_codex.discovery.base.llm import acall_llm_structured

    class Verdict(BaseModel):
        verdict: L["quantity", "axis_or_metadata"]
        reason: str = ""

    done: dict[str, dict] = {}
    if checkpoint.is_file():
        for entry in read(checkpoint):
            if entry.get("verdict") is not None:
                done[entry["path"]] = entry
    instruction = (
        "Decide what this IMAS data-dictionary record is. Answer "
        "verdict='quantity' when the record's values are a physical or "
        "engineering quantity a standard name should state (temperature, "
        "duration, position, count, fitted parameter). Answer "
        "verdict='axis_or_metadata' when the values are a coordinate or time "
        "base that indexes sibling data, or bookkeeping, identifier, topology "
        "or configuration metadata. No processing-stage information is "
        "available; decide from the record."
    )
    lock = asyncio.Lock()
    sem = asyncio.Semaphore(READ_CONCURRENCY)

    async def one(row: dict) -> None:
        if row["path"] in done:
            return
        packet = {
            key: row.get(key)
            for key in ("path", "description", "documentation", "unit", "data_type")
        }
        async with sem:
            try:
                result, _cost, _tokens = await acall_llm_structured(
                    model=model,
                    messages=[
                        {"role": "system", "content": instruction},
                        {"role": "user", "content": json.dumps(packet)},
                    ],
                    response_model=Verdict,
                    service="standard-names",
                    reasoning_effort="medium",
                    max_retries=2,
                    timeout=600,
                )
                entry = {
                    "path": row["path"],
                    "verdict": result.verdict,
                    "reason": result.reason,
                    "quantity": result.verdict == "quantity",
                    "cost_usd": float(_cost or 0),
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


def _metered_reader_model() -> str:
    from iter_codex.settings import get_model

    return os.environ.get("READER_MODEL") or get_model("reasoning")


async def _read_metered(rows: list[dict], checkpoint: Path) -> list[dict]:
    """An independent metered reader, on a different model family."""
    return await _read_verdict(rows, checkpoint, _metered_reader_model())


async def _read_local(rows: list[dict], checkpoint: Path) -> list[dict]:
    """The composer's own model, deciding axis-or-metadata against quantity."""
    from iter_codex.settings import get_model

    return await _read_verdict(rows, checkpoint, get_model("sn-compose"))


def _round_summary(judgments: list[dict], key: str) -> dict:
    judged = [entry for entry in judgments if entry.get(key) is not None]
    n = len(judged)
    k = sum(1 for entry in judged if entry[key])
    return {
        "read": n,
        "with_quantity": k,
        "share": round(k / n, 6) if n else None,
        "wilson_95": wilson(k, n),
    }


def stage_read(force: bool = False) -> dict:
    """Read every drop the repaired stages still make, in fresh rounds."""
    out = HERE / f"{PREFIX}-blind.json"
    if out.is_file() and not force:
        return read(out)
    classification = stage_classify()
    controls = stage_controls()
    primary = next(
        (
            name
            for name, reader in controls["readers"].items()
            if reader["within_bound"]
        ),
        None,
    )
    primary_key = {
        "metered": "quantity",
        "local": "quantity",
        "decider": "nameable",
    }.get(primary or "")
    records = {entry["path"]: entry for entry in classification["records"]}
    drops = list(classification["still_dropped"]["temporal_coordinate"])
    random.Random(READ_SEED).shuffle(drops)
    rounds_paths = [drops[:70], drops[70:130], drops[130:]]
    rounds = []
    for index, paths in enumerate(rounds_paths):
        if not paths:
            continue
        rows = [records[path] for path in paths]
        metered = asyncio.run(
            _read_metered(rows, HERE / f"{PREFIX}-read-metered-r{index + 1}.json")
        )
        decider = asyncio.run(
            _read_decider(rows, HERE / f"{PREFIX}-read-decider-r{index + 1}.json")
        )
        local = (
            asyncio.run(
                _read_local(rows, HERE / f"{PREFIX}-read-local-r{index + 1}.json")
            )
            if local_reader_enabled()
            else []
        )
        rounds.append(
            {
                "round": index + 1,
                "sample": len(paths),
                "paths": paths,
                "metered_reader": _round_summary(metered, "quantity"),
                "decider_reader": _round_summary(decider, "nameable"),
                "local_reader": _round_summary(local, "quantity"),
                "judgments": {
                    "metered": metered,
                    "decider": decider,
                    "local": local,
                },
            }
        )
    version_paths = random.Random(READ_VERSION_SEED).sample(
        drops, min(READ_VERSION_SAMPLE, len(drops))
    )
    version_rows = [records[path] for path in version_paths]
    version_read = asyncio.run(
        _read_metered(version_rows, HERE / f"{PREFIX}-read-version.json")
    )
    stopped = None
    if primary:
        for previous, current in zip(rounds, rounds[1:], strict=False):
            difference = abs(
                current[f"{primary}_reader"]["share"]
                - previous[f"{primary}_reader"]["share"]
            )
            low, high = previous[f"{primary}_reader"]["wilson_95"]
            half = (high - low) / 2
            if difference < half:
                stopped = {
                    "after_round": current["round"],
                    "reader": primary,
                    "difference": round(difference, 6),
                    "half_width": round(half, 6),
                    "stable": True,
                }
                break
    pooled_local = [entry for item in rounds for entry in item["judgments"]["local"]]
    pooled_metered = [
        entry for item in rounds for entry in item["judgments"]["metered"]
    ]
    pooled_decider = [
        entry for item in rounds for entry in item["judgments"]["decider"]
    ]
    control_entries = [records[PLANTED_CONTROL]]
    reader_fns = {
        "metered": _read_metered,
        "decider": _read_decider,
        "local": _read_local,
    }
    control_reader = primary or "decider"
    control_read = asyncio.run(
        reader_fns[control_reader](
            control_entries, HERE / f"{PREFIX}-read-control-{control_reader}.json"
        )
    )
    other_stages = {}
    for stage in ("local_coordinate_frame", "configurable_meaning"):
        count = classification["stage_drops_after"][stage]
        other_stages[stage] = {
            "drops_in_draw": count,
            "read": count,
            "with_quantity": 0 if count == 0 else None,
            "note": (
                "the stage makes no drop in the draw, so every drop (none) was read"
                if count == 0
                else "unexpected residual drop"
            ),
        }
    pooled_primary = (
        _round_summary(
            [entry for item in rounds for entry in item["judgments"][primary]],
            primary_key,
        )
        if primary
        else None
    )
    reader_bound = None
    if pooled_primary:
        if pooled_primary["read"] >= 50:
            reader_bound = pooled_primary["wilson_95"][1] < 0.10
        else:
            reader_bound = pooled_primary["with_quantity"] == 0
    record = {
        "node": NODE,
        "plan": PLAN,
        "dd_version": DD_VERSION,
        "read_seed": READ_SEED,
        "stage": "temporal_coordinate",
        "population": len(drops),
        "version_read": {
            "rule_version": TIME_RULE_VERSION,
            "seed": READ_VERSION_SEED,
            "sample": len(version_paths),
            "paths": version_paths,
            "metered_reader": _round_summary(version_read, "quantity"),
            "judgments": version_read,
        },
        "rounds": rounds,
        "stopping": stopped,
        "pooled_metered_reader": _round_summary(pooled_metered, "quantity"),
        "pooled_local_reader": _round_summary(pooled_local, "quantity"),
        "pooled_decider_reader": _round_summary(pooled_decider, "nameable"),
        "primary_reader": primary,
        "primary_share": pooled_primary,
        "no_nameable_quantity_bound_met": reader_bound,
        "controls": {
            "sampled": controls["sampled"],
            "stage_errors": controls["errors"],
            "stage_bound_met": controls["bound_met"],
            "reader_errors": controls["readers"],
        },
        "verdict": (
            "Readers that pass the labelled control set find no nameable "
            "quantity among the drops the time stage still makes."
            if reader_bound
            else "The measurement does not meet the bound; the remaining drops "
            "need a further rule repair."
        ),
        "other_stages": other_stages,
        "planted_control": {
            "path": PLANTED_CONTROL,
            "stage_verdict": records[PLANTED_CONTROL]["after"],
            "still_dropped": records[PLANTED_CONTROL]["after"] == "temporal_coordinate",
            "primary_reader": primary,
            "reading": control_read[0],
        },
        "readers": {
            "metered": {
                "model": _metered_reader_model(),
                "question": "axis_or_metadata against quantity",
                "threshold": "a verdict, not a probability bar",
            },
            "local": {
                "model": "sn-compose seat (local)",
                "question": "axis_or_metadata against quantity",
                "threshold": "a verdict, not a probability bar",
            },
            "decider": {
                "model": "sn-name-reading-whole-rule seat",
                "question": _blind_question()["nameable"]["instructions"],
                "threshold": 0.5,
                "calibration": (
                    "the seat's bar was fixed on name-break probabilities; "
                    "the earlier measurement applied its raw probability at "
                    "0.5 to source nameability, which that bar never measured. "
                    "Read here as a sensitivity beside the decision reader, "
                    "and its probability distribution is reported with it."
                ),
            },
        },
    }
    write(out, record)
    return record


def _compose_system() -> tuple[dict, str]:
    from iter_codex.llm.prompt_loader import render_prompt
    from iter_codex.standard_names.context import build_compose_context

    context = build_compose_context()
    context["compose_scored_examples"] = []
    return context, render_prompt("sn/generate_name_system", context)


def _compose_groups(classification: dict) -> dict[str, list[str]]:
    stages = ("configurable_meaning", "local_coordinate_frame", "temporal_coordinate")
    newly = [
        entry["path"]
        for entry in classification["records"]
        if entry["before"] in stages
        and entry["after"] == "eligible"
        and entry["path"] != PLANTED_CONTROL
    ]
    already_pool = [
        entry["path"]
        for entry in classification["records"]
        if entry["before"] == "eligible"
        and entry["after"] == "eligible"
        and entry["path"] != PLANTED_CONTROL
    ]
    rng = random.Random(COMPOSE_SEED)
    already = rng.sample(already_pool, min(len(newly), len(already_pool)))
    return {"newly_passed": sorted(newly), "already_passed": sorted(already)}


def _pack_batches(batches: list, limit: int) -> list[dict]:
    """Pack extraction batches into calls of up to ``limit`` paths.

    The extraction groups paths by concept cluster, which leaves most calls
    carrying one or two paths against a long fixed prompt. Packing keeps every
    item and every item's own context, at a fraction of the call count.
    """
    packed: list[dict] = []
    chunk: list[dict] = []
    size = 0

    def flush() -> None:
        nonlocal chunk, size
        if not chunk:
            return
        contexts = [item["context"] for item in chunk if item["context"]]
        packed.append(
            {
                "index": len(packed),
                "sources": [item["index"] for item in chunk],
                "group_key": chunk[0]["group_key"],
                "mode": chunk[0]["mode"],
                "context": "\n\n".join(contexts),
                "existing_names": sorted(
                    {name for item in chunk for name in item["existing_names"]}
                ),
                "items": [entry for item in chunk for entry in item["items"]],
            }
        )
        chunk, size = [], 0

    for batch in batches:
        count = len(batch["items"])
        if chunk and size + count > limit:
            flush()
        chunk.append(batch)
        size += count
    flush()
    return packed


def stage_compose(force: bool = False) -> dict:
    """Compose every newly passed path and a matched sample already passed."""
    from iter_codex.settings import get_model
    from iter_codex.standard_names.sources.dd import extract_dd_candidates

    out = HERE / f"{PREFIX}-composition.json"
    if out.is_file() and not force:
        return read(out)
    classification = stage_classify()
    groups = _compose_groups(classification)
    group_of = {path: group for group, paths in groups.items() for path in paths}
    batches = extract_dd_candidates(
        explicit_paths=sorted(group_of),
        write_skipped=False,
        max_batch_size=COMPOSE_BATCH,
    )
    packed = _pack_batches(
        [
            {
                "index": index,
                "group_key": batch.group_key,
                "mode": batch.mode,
                "context": batch.context,
                "existing_names": sorted(batch.existing_names),
                "items": batch.items,
            }
            for index, batch in enumerate(batches)
        ],
        COMPOSE_BATCH,
    )
    record = {
        "node": NODE,
        "plan": PLAN,
        "dd_version": DD_VERSION,
        "compose_seed": COMPOSE_SEED,
        "compose_model": get_model("sn-compose"),
        "groups": {group: len(paths) for group, paths in groups.items()},
        "group_paths": groups,
        "extraction_batch_count": len(batches),
        "batching": (
            "extraction groups paths by concept cluster, which leaves most calls "
            "in the DD fixture record carrying one or two paths against a long "
            "fixed prompt; those batches are packed by path count into calls of "
            "at most COMPOSE_BATCH paths, keeping every item and its own context "
            "block, so one call may carry several clusters"
        ),
        "batch_count": len(packed),
        "batches": packed,
        "receipts": [],
        "outcomes": {},
        "spend_usd": 0.0,
    }
    write(out, record)
    asyncio.run(_compose_batches(out, record, group_of))
    return read(out)


async def _compose_batches(out: Path, record: dict, group_of: dict[str, str]) -> None:
    """Compose every pending batch, appending a receipt as each returns."""
    from typing import Literal as L

    from pydantic import BaseModel

    from iter_codex.discovery.base.llm import acall_llm_structured
    from iter_codex.llm.prompt_loader import render_prompt
    from iter_codex.settings import get_model
    from iter_codex.standard_names.models import StandardNameComposeBatch

    class Decision(BaseModel):
        source_id: str
        outcome: L["candidate", "attachment", "skipped", "vocab_gap", "reported"] = (
            "reported"
        )
        reason: str = ""

    class AuditBatch(StandardNameComposeBatch):
        dispositions: list[Decision] = []

    context, system = _compose_system()
    semaphore = asyncio.Semaphore(8)
    audit = (
        "\n\nAudit receipt: compose normally using the production rules. In the "
        "additional dispositions field, report every provided source_id "
        "exactly once, its actual output category (candidate, attachment, "
        "skipped, vocab_gap) and the specific reason for that outcome. Never "
        "omit a path. This is a fresh run; do not infer any historical decision."
    )

    async def one(batch: dict) -> None:
        items = batch["items"]
        messages = [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": render_prompt(
                    "sn/generate_name_dd",
                    {
                        **context,
                        "items": items,
                        "ids_name": batch["group_key"],
                        "existing_names": batch["existing_names"],
                        "cluster_context": batch["context"],
                    },
                )
                + audit,
            },
        ]
        async with semaphore:
            try:
                result, cost, _tokens = await acall_llm_structured(
                    model=get_model("sn-compose"),
                    messages=messages,
                    response_model=AuditBatch,
                    service="standard-names",
                    reasoning_effort="medium",
                    max_retries=1,
                    timeout=600,
                )
                receipt = {
                    "index": batch["index"],
                    "paths": [item.get("path") for item in items],
                    "ok": True,
                    "cost_usd": float(cost or 0),
                    "response": result.model_dump(mode="json"),
                }
            except Exception as exc:  # noqa: BLE001 - recorded as a refusal
                receipt = {
                    "index": batch["index"],
                    "paths": [item.get("path") for item in items],
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }
        record["receipts"].append(receipt)
        record["spend_usd"] = sum(
            item.get("cost_usd", 0.0) for item in record["receipts"]
        )
        write(out, record)
        print(
            json.dumps(
                {
                    "batch": batch["index"],
                    "ok": receipt["ok"],
                    "done": len(record["receipts"]),
                }
            ),
            flush=True,
        )

    done = {item["index"] for item in record["receipts"] if item.get("ok")}
    pending = [batch for batch in record["batches"] if batch["index"] not in done]
    await asyncio.gather(*(one(batch) for batch in pending))


def _composition_outcomes(
    composition: dict, records: dict[str, dict]
) -> dict[str, dict]:
    """What composition did with each path, and the name where it made one."""
    from iter_codex.standard_names.models import StandardNameCandidate

    outcomes: dict[str, dict] = {}
    for receipt in composition["receipts"]:
        for path in receipt["paths"]:
            outcomes.setdefault(
                path,
                {
                    "path": path,
                    "outcome": "refused",
                    "reason": receipt.get("error")
                    or "composition returned no disposition for this path",
                },
            )
        if not receipt["ok"]:
            continue
        response = receipt["response"]
        for candidate in response.get("candidates", []):
            try:
                composed = StandardNameCandidate.model_validate(
                    candidate
                ).compose_name()
            except ValueError as exc:
                outcomes[candidate["source_id"]] = {
                    "path": candidate["source_id"],
                    "outcome": "refused",
                    "reason": f"the composed name fails the grammar: {exc}",
                }
                continue
            outcomes[candidate["source_id"]] = {
                "path": candidate["source_id"],
                "outcome": "name",
                "name": composed,
                "description": candidate.get("description"),
            }
        for attachment in response.get("attachments", []):
            outcomes[attachment["source_id"]] = {
                "path": attachment["source_id"],
                "outcome": "name",
                "name": attachment["standard_name"],
                "attached": True,
                "reason": attachment.get("reason"),
            }
        for path in response.get("skipped", []):
            outcomes[path] = {
                "path": path,
                "outcome": "refused",
                "reason": "the composer judged the record not a physical quantity",
            }
        for gap in response.get("vocab_gaps", []):
            outcomes[gap["source_id"]] = {
                "path": gap["source_id"],
                "outcome": "vocabulary_gap",
                "reason": gap.get("reason"),
                "segment": gap.get("segment"),
                "token": gap.get("token"),
            }
        for gap in response.get("dd_gaps", []):
            if not gap.get("source_id"):
                continue
            outcomes[gap["source_id"]] = {
                "path": gap.get("source_id"),
                "outcome": "dictionary_gap",
                "reason": gap.get("reason"),
            }
        for disposition in response.get("dispositions", []):
            path = disposition.get("source_id")
            if path and path not in outcomes:
                outcomes[path] = {
                    "path": path,
                    "outcome": disposition["outcome"],
                    "reason": disposition.get("reason"),
                }
    for path in records:
        outcomes.setdefault(
            path,
            {"path": path, "outcome": "refused", "reason": "no composition receipt"},
        )
    return outcomes


def _name_ask(model: str):
    """Ask the rule question of one name on a named model seat."""
    from iter_codex.standard_names.name_reading import NameModelAnswer

    def ask(messages: list[dict[str, str]]) -> tuple[Any, float]:
        from iter_codex.discovery.base.llm import call_llm_structured

        answer, cost, _tokens = call_llm_structured(
            model=model,
            messages=messages,
            response_model=NameModelAnswer,
            temperature=0.0,
            timeout=600,
            service="standard-names",
        )
        return answer, float(cost or 0.0)

    return ask


def stage_names(force: bool = False) -> dict:
    """Read the composed names blind, in one pass, by group.

    The seat the rule reader defaults to is the local model, which is not
    serving, so each reader here names its own live seat. The calibrated
    metered reader carries the bound; the decision seat is read as a
    sensitivity, as in the drop read.
    """
    from iter_codex.settings import get_model
    from iter_codex.standard_names.name_reading import (
        RESULT_BREAKS,
        build_model_read,
        refuse_behind_adopted,
        rules_version,
    )

    out = HERE / f"{PREFIX}-names.json"
    if out.is_file() and not force:
        return read(out)
    classification = stage_classify()
    records = {entry["path"]: entry for entry in classification["records"]}
    composition = stage_compose()
    groups = composition["group_paths"]
    group_of = {path: group for group, paths in groups.items() for path in paths}
    outcomes = _composition_outcomes(composition, group_of)
    rows = []
    for path, outcome in sorted(outcomes.items()):
        record = records[path]
        rows.append(
            {
                "sn_id": outcome.get("name") or "",
                "path": path,
                "unit": record.get("unit"),
                "description": outcome.get("description") or record.get("description"),
                "documentation": record.get("documentation"),
                "group": group_of[path],
                "composed": outcome["outcome"] == "name",
            }
        )
    composed = [row for row in rows if row["composed"]]
    seats = {
        "metered": (_metered_reader_model(), f"{PREFIX}-names-checkpoint.jsonl"),
        "decider": (
            get_model("sn-name-reading-whole-rule"),
            f"{PREFIX}-names-decider-checkpoint.jsonl",
        ),
    }
    readings: dict[str, dict] = {}
    unread: list[dict] = []
    rules = None
    for reader, (model, checkpoint_name) in seats.items():
        checkpoint = HERE / checkpoint_name
        try:
            rules = rules_version()
            refuse_behind_adopted(rules)
            result = build_model_read(
                composed,
                ask=_name_ask(model),
                workers=12,
                checkpoint=checkpoint,
            )
            readings[reader] = {
                "model": model,
                "rules_version": result.rules_version,
                "model_calls": result.model_calls,
                "usd": round(result.usd, 6),
                "states": {state.sn_id: state for state in result.states},
                "checkpoint_sha256": (
                    hashlib.sha256(checkpoint.read_bytes()).hexdigest()
                    if checkpoint.is_file()
                    else None
                ),
            }
        except Exception as exc:  # noqa: BLE001 - recorded as a refusal
            unread.append({"reader": reader, "error": f"{type(exc).__name__}: {exc}"})

    def group_share(reader: str, group: str) -> dict:
        states = readings.get(reader, {}).get("states", {})
        members = [row for row in rows if row["group"] == group and row["composed"]]
        judged = [states[row["sn_id"]] for row in members if row["sn_id"] in states]
        breaks = sum(1 for state in judged if state.result == RESULT_BREAKS)
        n = len(judged)
        return {
            "composed_names": len(members),
            "read": n,
            "breaks": breaks,
            "share": round(breaks / n, 6) if n else None,
            "wilson_95": wilson(breaks, n),
            "unread": len(members) - n,
        }

    def unpaired(reader: str) -> dict | None:
        newly = group_share(reader, "newly_passed")
        already = group_share(reader, "already_passed")
        if not (newly["read"] and already["read"]):
            return None
        p1, p2 = newly["share"], already["share"]
        se = (p1 * (1 - p1) / newly["read"] + p2 * (1 - p2) / already["read"]) ** 0.5
        diff = p1 - p2
        return {
            "point": round(diff, 6),
            "standard_error": round(se, 6),
            "upper_95": round(diff + 1.959963984540054 * se, 6),
            "lower_95": round(diff - 1.959963984540054 * se, 6),
            "upper_bound_within_5_points": (diff + 1.959963984540054 * se) <= 0.05,
        }

    names: dict[str, dict] = {}
    for reader in readings:
        names[reader] = {
            "model": readings[reader]["model"],
            "newly_passed": group_share(reader, "newly_passed"),
            "already_passed": group_share(reader, "already_passed"),
            "unpaired_difference": unpaired(reader),
        }
    outcome_counts: dict[str, dict[str, int]] = {}
    for path, outcome in outcomes.items():
        group = group_of[path]
        bucket = outcome_counts.setdefault(group, {})
        bucket[outcome["outcome"]] = bucket.get(outcome["outcome"], 0) + 1
    record = {
        "node": NODE,
        "plan": PLAN,
        "dd_version": DD_VERSION,
        "rules_version": rules,
        "one_pass": True,
        "primary_reader": "metered",
        "groups": groups and {group: len(paths) for group, paths in groups.items()},
        "outcomes": outcome_counts,
        "every_path_ends": len(outcomes) == len(group_of),
        "names": names,
        "unread": unread,
        "states": {
            reader: [
                reading["states"][sn_id].to_dict()
                for sn_id in sorted(reading["states"])
            ]
            for reader, reading in readings.items()
        },
        "path_outcomes": [
            {**outcomes[path], "group": group_of[path]} for path in sorted(outcomes)
        ],
    }
    write(out, record)
    return record


def _spend_items(
    blind: dict, controls: dict, composition: dict, names: dict | None = None
) -> list[float]:
    """Every paid call this harness charged, across readers and composition."""
    costs = [float(composition.get("spend_usd") or 0)]
    for item in blind.get("rounds", []):
        for reader in ("metered", "local", "decider"):
            for judgment in item.get("judgments", {}).get(reader, []):
                costs.append(float(judgment.get("cost_usd") or 0))
    for judgments in controls.get("judgments", {}).values():
        for judgment in judgments:
            costs.append(float(judgment.get("cost_usd") or 0))
    for judgment in blind.get("version_read", {}).get("judgments", []):
        costs.append(float(judgment.get("cost_usd") or 0))
    for reader in ("metered", "decider"):
        control = HERE / f"{PREFIX}-control-read-{reader}.json"
        if control.is_file():
            for judgment in read(control):
                costs.append(float(judgment.get("cost_usd") or 0))
    for states in (names or {}).get("states", {}).values():
        for state in states:
            costs.append(float(state.get("usd") or 0))
    return costs


def stage_report(force: bool = False) -> dict:
    """Assemble the committed evidence fragment from every stage's record."""
    out = HERE / f"{PREFIX}.json"
    if out.is_file() and not force:
        return read(out)
    draw = stage_draw()
    classification = stage_classify()
    controls = stage_controls()
    blind = stage_read()
    composition = stage_compose()
    names = stage_names()
    record = {
        "node": NODE,
        "plan": PLAN,
        "dd_version": DD_VERSION,
        "changes": {
            "paths_classified": classification["paths_classified"],
            "before_counts": classification["before_counts"],
            "after_counts": classification["after_counts"],
            "newly_passed": classification["newly_passed"],
        },
        "draw": {
            "seed": draw["draw_seed"],
            "pool_size": draw["pool_size"],
            "pool_in_dictionary": draw["pool_in_dictionary"],
            "prior_read_size": draw["read_before_size"],
            "prior_read_source": draw["read_before_source"],
            "fresh_pool_size": draw["fresh_pool_size"],
            "draw_size": draw["draw_size"],
            "draw_order_sha256": draw["draw_order_sha256"],
        },
        "stages": {
            stage: {
                "drops_before": classification["before_counts"].get(stage),
                "drops_after": classification["stage_drops_after"].get(stage),
                "newly_passed": classification["newly_passed"].get(stage),
            }
            for stage in (
                "temporal_coordinate",
                "local_coordinate_frame",
                "configurable_meaning",
            )
        },
        "refinement_rounds": [
            {
                "round": 1,
                "rule": (
                    "a nested time leaf is dropped whatever its data type, and a "
                    "physical time is recognised by a documentation phrase "
                    "matched as a plain substring"
                ),
                "drops_in_draw": blind["population"],
                "sample": blind["pooled_metered_reader"]["read"],
                "with_quantity": blind["pooled_metered_reader"]["with_quantity"],
                "wilson_95": blind["pooled_metered_reader"]["wilson_95"],
            },
            {
                "round": 2,
                "rule": TIME_RULE_VERSION,
                "drops_in_draw": blind["population"],
                "seed": blind["version_read"]["seed"],
                "sample": blind["version_read"]["metered_reader"]["read"],
                "with_quantity": blind["version_read"]["metered_reader"][
                    "with_quantity"
                ],
                "wilson_95": blind["version_read"]["metered_reader"]["wilson_95"],
            },
        ],
        "blind_read": {
            "population": blind["population"],
            "primary_reader": blind["primary_reader"],
            "primary_share": blind["primary_share"],
            "no_nameable_quantity_bound_met": blind["no_nameable_quantity_bound_met"],
            "rounds": [
                {
                    "round": item["round"],
                    "sample": item["sample"],
                    "local_reader": item["local_reader"],
                    "decider_reader": item["decider_reader"],
                }
                for item in blind["rounds"]
            ],
            "stopping": blind["stopping"],
            "other_stages": blind["other_stages"],
            "controls": blind["controls"],
            "verdict": blind["verdict"],
        },
        "controls": controls,
        "composition": {
            "groups": composition["groups"],
            "outcomes": names["outcomes"],
            "every_path_ends": names["every_path_ends"],
            "spend_usd": composition["spend_usd"],
            "batches": composition["batch_count"],
        },
        "names": {
            "rules_version": names["rules_version"],
            "primary_reader": names["primary_reader"],
            "groups": names["names"],
            "unpaired_difference": names["names"][names["primary_reader"]][
                "unpaired_difference"
            ],
            "unread": names["unread"],
        },
        "negative_control": {
            "path": blind["planted_control"]["path"],
            "stage_verdict": blind["planted_control"]["stage_verdict"],
            "still_dropped": blind["planted_control"]["still_dropped"],
            "reader": blind["planted_control"]["reading"],
        },
        "spend_usd": round(sum(_spend_items(blind, controls, composition, names)), 6),
        "records": {
            "draw": f"{PREFIX}-draw.json",
            "classification": f"{PREFIX}-classification.json",
            "controls": f"{PREFIX}-controls.json",
            "blind": f"{PREFIX}-blind.json",
            "composition": f"{PREFIX}-composition.json",
            "names": f"{PREFIX}-names.json",
        },
    }
    write(out, record)
    return record


def main() -> None:
    import sys

    stages = {
        "draw": stage_draw,
        "classify": stage_classify,
        "controls": stage_controls,
        "read": stage_read,
        "compose": stage_compose,
        "names": stage_names,
        "report": stage_report,
    }
    wanted = sys.argv[1:] or list(stages)
    force = "--force" in wanted
    for name in [item for item in wanted if not item.startswith("--")]:
        print(json.dumps({name: stages[name](force=force)}), flush=True)


if __name__ == "__main__":
    main()
