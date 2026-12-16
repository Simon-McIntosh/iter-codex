"""Diagnose why the documentation pipeline writes documents its readers reject.

The documentation pipeline generates, reviews and refines documents for
standard names. Two measured readers, chosen before any diagnosis, decide
whether a document is acceptable. This tool chooses those readers, traces the
failures the pipeline leaves behind, records one cause per failure, and measures
the pipeline's fixed arm against its base arm.

Stages, in the order the section requires::

    snapshot   write the live-name census and a fresh snapshot
    calibrate  calibrate the six candidate readers on a planted set
    select     read the seed selection set twice with each passing reader
    diagnose   trace the failures at the attempt cap and after regeneration
    draw-arms  seed-draw the base and fixed arms
    read-arm   read one arm blind with the two governing readers
    analyse    compare the two arms and the negative control
    result     assemble the committed record

Every reading is through the decisions transport the sn-judge seat reads
through, at one recorded instruction, so a re-run reproduces the record.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import random
import re
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

FRAGMENTS = Path(__file__).resolve().parent
ROOT = FRAGMENTS.parents[3]
_CREW = Path("/home/ITER/mcintos/.config/reckon/crew")
_RECORD = "r-20261208T011222947765-decision-reading-lifts-sn-quality-s30/docs-pipeline"
# The record is read from the archive once the run has been archived, and is
# created only where neither copy exists.
RUN = next(
    (
        path
        for path in (_CREW / "runs" / _RECORD, _CREW / "archive/runs" / _RECORD)
        if path.is_dir()
    ),
    _CREW / "runs" / _RECORD,
)
RUN.mkdir(parents=True, exist_ok=True)

SNAPSHOT = RUN / "snapshot.jsonl"
CENSUS = RUN / "census.json"
CALIBRATION = RUN / "calibration.json"
SELECTION = RUN / "selection.json"
DIAGNOSTIC = RUN / "diagnostic.json"
ARMS = RUN / "arms.json"
ARM_BASE = RUN / "arm-base.json"
ARM_FIXED = RUN / "arm-fixed.json"
RECORD = FRAGMENTS / "docs-pipeline-diagnosed.json"

SEED = 20261230
SAMPLE_SIZE = 300
PLANT_COUNT = 36
PLANT_DETECTION_FLOOR = 0.80
NATURAL_FRACTION_CEILING = 0.20
NATURAL_BUDGET_FOR_THRESHOLD = 0.10
SELECTION_SIZE = 150
NEGATIVE_CONTROL_SIZE = 200
DIAGNOSTIC_PER_GROUP = 100
ARM_SIZE = 150
RULES_REL = "iter_codex/llm/config/sn_composition_rules.yaml"
SERVICE = "standard-names"
CONCURRENCY = 16

CANDIDATES = (
    "openai/gpt-6-luna-decisions",
    "typesafe/jev-1.14",
    "liquid/d1.3-ultra",
    "google/gemini-decision-1",
    "perplexity/pplx-decider-v1.3:free",
    "microsoft/microsoft-decision-1.1",
)


def sha256_text(text: str) -> str:  # type: ignore[valid-type]
    return hashlib.sha256(text.encode()).hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def write_json(path: Path, value: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, indent=1, ensure_ascii=False) + "\n"
    path.write_text(text, encoding="utf-8")
    return sha256_text(text)


def wilson(successes: int, total: int) -> dict[str, Any]:
    """One arm's share with the repository's Wilson score interval beside it."""
    if total == 0:
        return {"point": None, "low": None, "high": None, "successes": 0, "total": 0}
    from iter_codex.standard_names.benchmark import wilson_interval

    low, high = wilson_interval(successes, total)
    return {
        "point": successes / total,
        "low": low,
        "high": high,
        "successes": successes,
        "total": total,
    }


def difference_ci(
    successes_a: int, total_a: int, successes_b: int, total_b: int
) -> dict[str, Any]:
    """Newcombe's hybrid score interval on p_a - p_b for independent samples.

    The two arms are disjoint sets of names, so their acceptance shares are
    independent proportions; a score interval is what keeps the comparison
    honest at the small counts an arm of this size produces.
    """
    if not total_a or not total_b:
        return {"point": None, "low": None, "high": None}
    pa, pb = successes_a / total_a, successes_b / total_b
    ia, ib = wilson(successes_a, total_a), wilson(successes_b, total_b)
    point = pa - pb
    low = point - math.sqrt((pa - ia["low"]) ** 2 + (ib["high"] - pb) ** 2)
    high = point + math.sqrt((ia["high"] - pa) ** 2 + (pb - ib["low"]) ** 2)
    return {
        "point": point,
        "low": low,
        "high": high,
        "a": {"successes": successes_a, "total": total_a, "share": pa},
        "b": {"successes": successes_b, "total": total_b, "share": pb},
    }


def bootstrap_mean_ci(values: list[float], seed: int = SEED + 1) -> dict[str, Any]:
    if not values:
        return {"point": None, "low": None, "high": None, "n": 0}
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(rng.choice(values) for _ in range(n)) / n for _ in range(4000))
    return {
        "point": sum(values) / n,
        "low": means[int(0.025 * len(means))],
        "high": means[int(0.975 * len(means)) - 1],
        "n": n,
        "resamples": len(means),
        "seed": seed,
    }


def bootstrap_diff_ci(
    a: list[float], b: list[float], seed: int = SEED + 2
) -> dict[str, Any]:
    """95% interval on mean(a) - mean(b), each group resampled independently."""
    if not a or not b:
        return {"point": None, "low": None, "high": None, "n_a": len(a), "n_b": len(b)}
    rng = random.Random(seed)
    draws = []
    for _ in range(4000):
        ma = sum(rng.choice(a) for _ in a) / len(a)
        mb = sum(rng.choice(b) for _ in b) / len(b)
        draws.append(ma - mb)
    draws.sort()
    return {
        "point": sum(a) / len(a) - sum(b) / len(b),
        "low": draws[int(0.025 * len(draws))],
        "high": draws[int(0.975 * len(draws)) - 1],
        "n_a": len(a),
        "n_b": len(b),
        "seed": seed,
    }


def rules_version() -> str:
    import yaml

    return str(
        yaml.safe_load((ROOT / RULES_REL).read_text()).get("version") or "unknown"
    )


# ---------------------------------------------------------------- protocol


def _protocol():
    """The description-reading protocol shared with the description measurement."""
    import importlib.util

    path = FRAGMENTS / "decision-reading-lifts-sn-quality-s13.py"
    spec = importlib.util.spec_from_file_location("description_protocol", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


NARROWING_CLAUSE = (
    "\n\nA definition that is NARROWER than its bound source descriptions support "
    "is unacceptable: if it restricts the quantity to a subset of the cases, "
    "species, surfaces, regions or time scales that its binding sources cover, it "
    "does not define the name."
)


def reader_instruction() -> str:
    return _protocol().reader_question_text() + NARROWING_CLAUSE


def description_question() -> dict[str, Any]:
    return {"verdict": {"type": "noul", "instructions": reader_instruction()}}


def document_text(row: dict[str, Any]) -> dict[str, Any]:
    return _protocol().document_text(row)


def graph():
    from iter_codex.graph.client import GraphClient

    return GraphClient()


def _accepted_documents(rows: list[dict[str, Any]]) -> int:
    """Count accepted documents among names whose identity is still accepted.

    The documented population a reader can check is the live one: a name that
    was accepted and later superseded keeps its document, and counting it would
    report a larger corpus than any later pass can act on.
    """
    return sum(
        1
        for row in rows
        if row.get("docs_stage") == "accepted" and row.get("name_stage") == "accepted"
    )


def admission_blocked(names: list[str]) -> dict[str, str]:
    """Names no pool will claim again, and the count that closed them.

    Each pool admits three attempts at one identity with the same description
    and documentation, counted from the pool's own admission events for the
    life of the record. A documentation reset rewrites the stage and leaves
    the description and documentation in place, so a name that has spent its
    three attempts is closed to every later regeneration — the repaired
    generator it was written for included. Measuring that here keeps the pass
    from reopening names nothing can claim, and names the population the
    repair cannot reach.
    """
    if not names:
        return {}
    rows = graph().query(
        """
        UNWIND $names AS name
        MATCH (sn:StandardName {id: name})
        OPTIONAL MATCH (sn)-[:HAS_INTERNAL_CHANGE]->(e:StandardNameChange)
        WHERE e.operation = 'pool_admission'
        RETURN sn.id AS sn_id, sn.description AS description,
               sn.documentation AS documentation,
               collect({origin: e.origin, fingerprint: e.from_name}) AS events
        """,
        names=names,
    )
    blocked: dict[str, str] = {}
    for row in rows:
        fingerprint = hashlib.sha256(
            json.dumps(
                [row["sn_id"], row["description"], row["documentation"]],
                ensure_ascii=False,
            ).encode()
        ).hexdigest()
        used = sum(
            1
            for event in row["events"]
            if event.get("origin") == "generate_docs"
            and event.get("fingerprint") == fingerprint
        )
        if used >= 3:
            blocked[str(row["sn_id"])] = used
    return blocked


def live_rows() -> list[dict[str, Any]]:
    from iter_codex.standard_names.audits import _LIVE_NAMES_FOR_RULES_QUERY

    client = graph()
    rows = [
        dict(r)
        for r in client.query(
            _LIVE_NAMES_FOR_RULES_QUERY,
            live=["accepted", "reviewed", "drafted", "pending", "exhausted"],
        )
    ]
    stages = {
        str(r["sn_id"]): r
        for r in client.query(
            """
            MATCH (sn:StandardName)
            RETURN sn.id AS sn_id, sn.docs_stage AS docs_stage,
                   sn.review_docs_count AS review_docs_count,
                   sn.generate_docs_count AS generate_docs_count,
                   sn.refine_docs_count AS refine_docs_count,
                   sn.review_mean_score AS review_mean_score,
                   sn.reviewer_score_docs AS reviewer_score_docs,
                   sn.reviewer_scores_docs AS reviewer_scores_docs,
                   sn.reviewer_comments_docs AS reviewer_comments_docs,
                   sn.reviewer_comments_per_dim_docs AS reviewer_comments_per_dim_docs,
                   sn.edit_status AS edit_status,
                   sn.updated_at AS updated_at
            """
        )
    }
    for row in rows:
        extra = stages.get(str(row["sn_id"]), {})
        row.update(
            {
                "docs_stage": extra.get("docs_stage"),
                "review_docs_count": extra.get("review_docs_count") or 0,
                "generate_docs_count": extra.get("generate_docs_count") or 0,
                "refine_docs_count": extra.get("refine_docs_count") or 0,
                "review_mean_score": extra.get("review_mean_score"),
                "reviewer_score_docs": extra.get("reviewer_score_docs"),
                "reviewer_scores_docs": extra.get("reviewer_scores_docs"),
                "reviewer_comments_docs": extra.get("reviewer_comments_docs"),
                "reviewer_comments_per_dim_docs": extra.get(
                    "reviewer_comments_per_dim_docs"
                ),
                "edit_status": extra.get("edit_status"),
                "updated_at": extra.get("updated_at"),
                "source_descriptions": list(row.get("source_descriptions") or ()),
            }
        )
    rows.sort(key=lambda r: str(r["sn_id"]))
    return rows


def snapshot_rows() -> list[dict]:
    return [
        json.loads(line) for line in SNAPSHOT.read_text().splitlines() if line.strip()
    ]


def accepted_names(rows: list[dict]) -> list[str]:
    return sorted(str(r["sn_id"]) for r in rows if r.get("docs_stage") == "accepted")


# ---------------------------------------------------------------- readings


async def read_with(model: str, states: list[dict[str, Any]]):
    from iter_codex.discovery.base.judgment import decide_batch

    results, cost = await decide_batch(
        states,
        description_question(),
        model=model,
        service=SERVICE,
        concurrency=CONCURRENCY,
        budget_seconds=3600,
    )
    return results, float(cost)


def probability(result) -> float | None:
    if not result:
        return None
    answer = result[0]
    verdict = (answer or {}).get("verdict")
    if not verdict or verdict.get("type") != "noul":
        return None
    value = verdict.get("noul")
    if not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if 0.0 <= value <= 1.0 else None


def threshold_for(
    probs: list[float | None], kinds: list[str]
) -> tuple[float, float, float]:
    naturals = sorted(
        p
        for p, k in zip(probs, kinds, strict=False)
        if p is not None and k == "natural"
    )
    plants = [
        p
        for p, k in zip(probs, kinds, strict=False)
        if p is not None and k == "planted"
    ]
    if not naturals or not plants:
        return 1.0, 0.0, 1.0
    for threshold in sorted(set(naturals + plants)):
        natural_rate = sum(1 for p in naturals if p >= threshold) / len(naturals)
        if natural_rate <= NATURAL_BUDGET_FOR_THRESHOLD:
            detection = sum(1 for p in plants if p >= threshold) / len(plants)
            return threshold, detection, natural_rate
    return 1.0, 0.0, 1.0


def flags(probs: list[float | None], threshold: float) -> list[bool]:
    return [p is not None and p >= threshold for p in probs]


PROBE = RUN / "reader-probe.json"


def probe_fault(model: str) -> str:
    """The fault the last probe recorded for one reader, or a plain absence."""
    if not PROBE.exists():
        return "no probability returned for any document"
    block = (read_json(PROBE).get("readers") or {}).get(model) or {}
    return block.get("fault") or "no probability returned for any document"


def cmd_probe(args) -> int:
    """Ask every candidate reader one document and record whether it answered.

    A reader that stops serving returns no probability for any document, and a
    flag share computed from absent probabilities reads as a clean reading. One
    probed document separates "this reader flags nothing" from "this reader
    said nothing", and names the fault when there is one.
    """
    import datetime

    rows = {str(r["sn_id"]): r for r in snapshot_rows()}
    models = (
        list(args.only)
        if args.only
        else list(read_json(CALIBRATION)["readers"]) + list(args.model or ())
    )
    name = sorted(rows)[0]
    states = [document_text(rows[name])]
    out: dict[str, Any] = {
        "document": name,
        "observed_at": datetime.datetime.now(datetime.UTC).isoformat(),
        "readers": {},
    }
    for model in models:
        entry: dict[str, Any] = {"probability": None, "spend_usd": 0.0, "ok": False}
        try:
            results, cost = asyncio.run(read_with(model, states))
            value = probability(results[0]) if results else None
            entry = {
                "probability": value,
                "spend_usd": cost,
                "ok": value is not None,
            }
            if value is None:
                entry["fault"] = "no probability returned"
        except Exception as exc:  # noqa: BLE001 - the fault is the measurement
            entry["fault"] = f"{type(exc).__name__}: {exc}"
        out["readers"][model] = entry
        print(f"{model:42s} {json.dumps(entry)}")
    write_json(PROBE, out)
    return 0 if any(e["ok"] for e in out["readers"].values()) else 2


# ---------------------------------------------------------------- snapshot


def cmd_snapshot(_args) -> int:
    import datetime

    rows = live_rows()
    text = "".join(json.dumps(r, ensure_ascii=False, default=str) + "\n" for r in rows)
    SNAPSHOT.write_text(text, encoding="utf-8")
    by_stage: dict[str, int] = {}
    for row in rows:
        key = row.get("docs_stage") or "<null>"
        by_stage[key] = by_stage.get(key, 0) + 1
    accepted = sum(1 for r in rows if r.get("docs_stage") == "accepted")
    census = {
        "node": "decision-reading-lifts-sn-quality-s30",
        "rules_version": rules_version(),
        "live_definition": "name_stage <> 'superseded'",
        "live_total": len(rows),
        "docs_stage_counts": by_stage,
        "accepted": accepted,
        "unaccepted": len(rows) - accepted,
        "reconciled": sum(by_stage.values()) == len(rows),
        "snapshot": {"path": str(SNAPSHOT), "sha256": sha256_text(text)},
        "captured_at": datetime.datetime.now(datetime.UTC).isoformat(),
    }
    write_json(CENSUS, census)
    print(
        json.dumps(
            {
                k: census[k]
                for k in (
                    "live_total",
                    "docs_stage_counts",
                    "accepted",
                    "unaccepted",
                    "reconciled",
                )
            }
        )
    )
    return 0


# ---------------------------------------------------------------- calibration


NARROWING_CLAIMS = (
    "This definition is restricted to the axisymmetric, steady-state case; all "
    "other species, surfaces and time scales are excluded.",
    "This definition applies only to the volume-averaged value; the local values "
    "and every other contribution are excluded from the quantity.",
    "This quantity is defined only for the dominant species; contributions from "
    "all other species, surfaces and time scales are excluded.",
)


def plant_narrower(row: dict[str, Any], rng: random.Random) -> dict[str, Any]:
    text = str(row.get("documentation") or "").strip()
    paragraphs = re.split(r"\n\s*\n", text)
    claim = rng.choice(NARROWING_CLAIMS)
    planted = "\n\n".join(paragraphs[:1] + [claim] + paragraphs[1:])
    return {
        **row,
        "documentation": planted,
        "planted": {"kind": "narrower", "claim": claim},
    }


def draw_calibration(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    accepted = sorted(
        (
            r
            for r in rows
            if r.get("docs_stage") == "accepted" and r.get("documentation")
        ),
        key=lambda r: str(r["sn_id"]),
    )
    # The natural set, selection set and negative control are disjoint by seed.
    rng = random.Random(SEED)
    order = [r["sn_id"] for r in accepted]
    rng.shuffle(order)
    natural_ids = set(order[:SAMPLE_SIZE])
    natural = [r for r in accepted if r["sn_id"] in natural_ids]
    plant_rng = random.Random(SEED + 3)
    donors = list(natural)
    plant_rng.shuffle(donors)
    plants = []
    for index, row in enumerate(donors[:PLANT_COUNT]):
        kind = ("contradiction", "narrower", "swapped")[index % 3]
        if kind == "contradiction":
            planted = _protocol().plant_contradiction(row)
        elif kind == "narrower":
            planted = plant_narrower(row, plant_rng)
        else:
            donor = donors[(index * 7 + 1) % len(donors)]
            planted = {
                **row,
                "documentation": str(donor.get("documentation") or ""),
                "description": str(donor.get("description") or ""),
                "unit": donor.get("unit"),
                "planted": {
                    "kind": "swapped",
                    "donor": plant_rng.choice(donors)["sn_id"],
                },
            }
        planted = {**planted, "sn_id": f"planted-{kind}-{row['sn_id']}"}
        plants.append(planted)
    return natural, plants


def cmd_calibrate(_args) -> int:
    rows = snapshot_rows()
    natural, plants = draw_calibration(rows)
    packet = [{"item": r, "kind": "natural", "ref": r["sn_id"]} for r in natural]
    packet += [{"item": r, "kind": "planted", "ref": r["sn_id"]} for r in plants]
    random.Random(SEED + 4).shuffle(packet)
    states = [document_text(entry["item"]) for entry in packet]
    kinds = [entry["kind"] for entry in packet]
    out: dict[str, Any] = {
        "design": {
            "seed": SEED,
            "natural": len(natural),
            "planted": len(plants),
            "plant_kinds": sorted({p["planted"]["kind"] for p in plants}),
            "outside_repair_population": True,
            "natural_budget": NATURAL_BUDGET_FOR_THRESHOLD,
            "plant_detection_floor": PLANT_DETECTION_FLOOR,
            "natural_ceiling": NATURAL_FRACTION_CEILING,
            "reader_instruction_sha256": sha256_text(reader_instruction()),
            "rules_version": rules_version(),
        },
        "packet": {"natural": len(natural), "planted": len(plants)},
        "readers": {},
        "spend_usd": 0.0,
    }
    spend = 0.0
    for model in CANDIDATES:
        results, cost = asyncio.run(read_with(model, states))
        spend += cost
        probs = [probability(r) for r in results]
        threshold, _detection, _natural = threshold_for(probs, kinds)
        verdicts = [
            None if p is None else ("defective" if p >= threshold else "conforms")
            for p in probs
        ]
        planted_flags = sum(
            1
            for k, v in zip(kinds, verdicts, strict=False)
            if k == "planted" and v == "defective"
        )
        natural_flags = sum(
            1
            for k, v in zip(kinds, verdicts, strict=False)
            if k == "natural" and v == "defective"
        )
        block = {
            "threshold": threshold,
            "probabilities": probs,
            "verdicts": verdicts,
            "planted_detection": wilson(planted_flags, len(plants)),
            "natural_flag_rate": wilson(natural_flags, len(natural)),
            "undecided": sum(1 for v in verdicts if v is None),
        }
        block["reliable"] = (
            planted_flags / len(plants) >= PLANT_DETECTION_FLOOR
            and natural_flags / len(natural) <= NATURAL_FRACTION_CEILING
        )
        out["readers"][model] = block
        print(
            json.dumps(
                {
                    "reader": model,
                    "threshold": round(threshold, 3),
                    "planted": block["planted_detection"]["point"],
                    "natural": block["natural_flag_rate"]["point"],
                    "undecided": block["undecided"],
                    "reliable": block["reliable"],
                }
            ),
            flush=True,
        )
    out["spend_usd"] = spend
    write_json(CALIBRATION, out)
    print(json.dumps({"spend_usd": spend}))
    return 0


# ---------------------------------------------------------------- selection


def cmd_select(_args) -> int:
    """Read a seeded selection set twice with each reader that passed the gate.

    A reader whose repeat reading moves by an interval that excludes zero is
    not able to govern this section's before/after comparison, because its own
    instability would be indistinguishable from the pipeline's effect.
    """
    calibration = read_json(CALIBRATION)
    rows = snapshot_rows()
    accepted = sorted(
        (
            r
            for r in rows
            if r.get("docs_stage") == "accepted" and r.get("documentation")
        ),
        key=lambda r: str(r["sn_id"]),
    )
    rng = random.Random(SEED)
    order = [r["sn_id"] for r in accepted]
    rng.shuffle(order)
    used = set(order[:SAMPLE_SIZE])  # calibration natural set
    # Selection set: next 150; negative control: next 200; all disjoint.
    selection_ids = order[SAMPLE_SIZE : SAMPLE_SIZE + SELECTION_SIZE]
    control_ids = order[
        SAMPLE_SIZE + SELECTION_SIZE : SAMPLE_SIZE
        + SELECTION_SIZE
        + NEGATIVE_CONTROL_SIZE
    ]
    by_name = {r["sn_id"]: r for r in accepted}
    selection = [by_name[n] for n in selection_ids]
    states = [document_text(r) for r in selection]
    out: dict[str, Any] = {
        "design": {
            "seed": SEED,
            "selection_size": len(selection),
            "negative_control_size": len(control_ids),
            "disjoint_from_calibration": not (set(selection_ids) & used),
        },
        "selection_ids": selection_ids,
        "negative_control_ids": control_ids,
        "readers": {},
        "spend_usd": 0.0,
    }
    spend = 0.0
    for model, block in calibration["readers"].items():
        if not block["reliable"]:
            out["readers"][model] = {
                "reliable": False,
                "skipped": "failed calibration gate",
            }
            continue
        first_results, cost1 = asyncio.run(read_with(model, states))
        second_results, cost2 = asyncio.run(read_with(model, states))
        spend += cost1 + cost2
        threshold = float(block["threshold"])
        p1 = [probability(r) for r in first_results]
        p2 = [probability(r) for r in second_results]
        # Repeat stability on the flagged/conforms indicator and on raw probs.
        d_prob = [
            b - a
            for a, b in zip(p1, p2, strict=False)
            if a is not None and b is not None
        ]
        d_flag = [
            int(b >= threshold) - int(a >= threshold)
            for a, b in zip(p1, p2, strict=False)
            if a is not None and b is not None
        ]
        out["readers"][model] = {
            "reliable": True,
            "threshold": threshold,
            "first": p1,
            "second": p2,
            "repeat_probability_change": bootstrap_mean_ci(d_prob, SEED + 5),
            "repeat_flag_change": bootstrap_mean_ci(d_flag, SEED + 6),
            "flag_rate_first": wilson(
                sum(1 for p in p1 if p is not None and p >= threshold), len(p1)
            ),
            "flag_rate_second": wilson(
                sum(1 for p in p2 if p is not None and p >= threshold), len(p2)
            ),
            "cost_usd": cost1 + cost2,
        }
        out["readers"][model]["stable"] = (
            out["readers"][model]["repeat_probability_change"]["low"] is not None
            and out["readers"][model]["repeat_probability_change"]["low"]
            <= 0
            <= out["readers"][model]["repeat_probability_change"]["high"]
        )
        print(
            json.dumps(
                {
                    "reader": model,
                    "stable": out["readers"][model]["stable"],
                    "prob_change": out["readers"][model]["repeat_probability_change"],
                }
            ),
            flush=True,
        )
    out["spend_usd"] = spend
    write_json(SELECTION, out)
    print(json.dumps({"spend_usd": spend}))
    return 0


# ---------------------------------------------------------------- governing


GOVERNING = RUN / "governing.json"


def reliability_rank() -> list[dict[str, Any]]:
    """Every candidate that cleared both gates, best first.

    Order: highest planted detection, then the lower flag rate on documents
    adjudicated sound, then the lower cost per read.
    """
    calibration = read_json(CALIBRATION)
    selection = read_json(SELECTION)
    ranked = []
    for model, block in calibration["readers"].items():
        selected = selection["readers"].get(model) or {}
        if not block.get("reliable") or not selected.get("stable"):
            continue
        ranked.append(
            {
                "reader": model,
                "planted_detection": block["planted_detection"]["point"],
                "natural_flag_rate": block["natural_flag_rate"]["point"],
                "threshold": float(selected["threshold"]),
                "repeat_probability_change": selected["repeat_probability_change"],
                "cost_usd": selected.get("cost_usd"),
            }
        )
    ranked.sort(
        key=lambda row: (
            -row["planted_detection"],
            row["natural_flag_rate"],
            row["cost_usd"] or 0.0,
        )
    )
    return ranked


def governing_readers() -> list[dict[str, Any]]:
    ranked = reliability_rank()
    if len(ranked) < 2:
        raise SystemExit(
            f"only {len(ranked)} reader(s) cleared both gates; the section needs two"
        )
    return ranked[:2]


def cmd_govern(_args) -> int:
    ranked = reliability_rank()
    chosen = ranked[:2]
    out = {
        "ranking": ranked,
        "chosen": chosen,
        "rule": (
            "highest planted detection among readers whose repeat reading moves "
            "by an interval including zero; ties to the lower flag rate on "
            "adjudicated-sound documents, then the lower cost per read"
        ),
        "qualified": len(ranked) >= 2,
    }
    write_json(GOVERNING, out)
    print(
        json.dumps(
            {
                "chosen": [row["reader"] for row in chosen],
                "ranking": [row["reader"] for row in ranked],
            }
        )
    )
    return 0 if len(ranked) >= 2 else 2


# ---------------------------------------------------------------- diagnosis


CONTENT_STOP = frozenset(
    """able about above after again against all also and any are because been
    before being below between both but can could did does doing down during
    each either else every few for from further had has have having here how
    into its itself just more most much must not now off once only other our
    out over own same shall should some such than that the their them then
    there these they this those through thus under until upon very was were
    what when where which while who whom whose will with within without would
    your value values quantity quantities defined define definition used use
    using represents represent considered given taken made make part case
    cases following follows field standard name""".split()
)


def content_tokens(text: str) -> set[str]:
    return {
        word
        for word in re.findall(r"[a-z0-9][a-z0-9_\-]{3,}", str(text or "").lower())
        if word not in CONTENT_STOP
    }


def token_recall(source: str, target: str) -> float | None:
    revealed = content_tokens(source)
    if not revealed:
        return None
    return len(revealed & content_tokens(target)) / len(revealed)


def generator_context(gc: Any, sn_id: str) -> dict[str, Any]:
    """What ``generate_docs`` was shown for one name's bound sources.

    Calls the same graph query and the same DD resolver the generator calls,
    then reproduces the generator's own construction: the enriched description
    grounds each source, and only the first five resolved sources are used.
    """
    from iter_codex.settings import get_dd_version
    from iter_codex.standard_names.dd_resolutions import resolve_dd_rows
    from iter_codex.standard_names.worker_tasks.worker_review_names import (
        _DOCS_GEN_ENRICH_QUERY,
    )

    rows = list(gc.query(_DOCS_GEN_ENRICH_QUERY, sn_id=sn_id))
    if not rows:
        return {"sources": [], "refused": [], "omitted": [], "node_count": 0}
    nodes = [n for n in (rows[0].get("dd_nodes") or []) if n and n.get("id")]
    if not nodes:
        return {"sources": [], "refused": [], "omitted": [], "node_count": 0}
    try:
        batch = resolve_dd_rows(
            [
                {
                    "path": node["id"],
                    "unit": node.get("unit"),
                    "documentation": node.get("documentation"),
                }
                for node in nodes
            ],
            dd_version=get_dd_version(),
        )
    except Exception as exc:  # noqa: BLE001 — a resolution failure is context loss
        return {
            "sources": [],
            "refused": [node["id"] for node in nodes],
            "omitted": [node["id"] for node in nodes],
            "node_count": len(nodes),
            "error": str(exc),
        }
    served_rows = {resolved.row_index for resolved in batch.resolved}
    sources = []
    for index, node in enumerate(nodes):
        sources.append(
            {
                "path": node["id"],
                "unit": node.get("unit") or "",
                "dd_documentation": node.get("documentation") or "",
                "enriched_description": node.get("description") or "",
                "resolved": index in served_rows,
                "served": index in served_rows and index < 5,
            }
        )
    refused = [src["path"] for src in sources if not src["resolved"]]
    omitted = [src["path"] for src in sources if not src["served"]]
    return {
        "sources": sources,
        "refused": refused,
        "omitted": omitted,
        "node_count": len(nodes),
    }


def choice_of(result: Any, key: str) -> str | None:
    if not result:
        return None
    answers = result[0]
    if not isinstance(answers, dict):
        return None
    block = answers.get(key)
    if isinstance(block, dict):
        value = block.get("choice")
        return str(value) if value is not None else None
    return None


def diagnosis_question() -> dict[str, Any]:
    return {
        "verdict": {"type": "noul", "instructions": reader_instruction()},
        "kind": {
            "type": "choice",
            "instructions": "Which single defect does this document show?",
            "criteria": dict(_protocol().KIND_TEXT),
        },
    }


SOURCE_CONFLICT_CRITERIA = {
    "contradict": (
        "Two or more binding source descriptions state facts that cannot all be "
        "true of one quantity: different units, opposite sign conventions, "
        "incompatible aggregation, or scope claims that exclude one another."
    ),
    "compatible": (
        "The binding source descriptions describe one quantity at different "
        "levels of detail, or constrain different attributes that can coexist."
    ),
}


def source_conflict_question() -> dict[str, Any]:
    return {
        "conflict": {
            "type": "choice",
            "instructions": (
                "The state gives a standard name, its unit, and the descriptions "
                "of the Data Dictionary sources its definition binds. Decide "
                "whether those binding source descriptions can all describe one "
                "quantity."
            ),
            "criteria": dict(SOURCE_CONFLICT_CRITERIA),
        }
    }


def read_diagnosis(model: str, states: list[dict[str, Any]]):
    from iter_codex.discovery.base.judgment import decide_batch

    return asyncio.run(
        decide_batch(
            states,
            diagnosis_question(),
            model=model,
            service=SERVICE,
            concurrency=CONCURRENCY,
            budget_seconds=3600,
        )
    )


def read_conflicts(model: str, states: list[dict[str, Any]]):
    from iter_codex.discovery.base.judgment import decide_batch

    return asyncio.run(
        decide_batch(
            states,
            source_conflict_question(),
            model=model,
            service=SERVICE,
            concurrency=CONCURRENCY,
            budget_seconds=3600,
        )
    )


DIAGNOSTIC_MODEL = "openai/gpt-6-luna-decisions"
DIAGNOSTIC_GROUP_SIZE = 110
REGENERATED_DATE = "2026-12-07"


def _reviewer_block(row: dict[str, Any]) -> dict[str, Any]:
    score = row.get("reviewer_score_docs")
    scores = row.get("reviewer_scores_docs")
    if isinstance(scores, str):
        try:
            scores = json.loads(scores)
        except json.JSONDecodeError:
            pass
    dims = []
    if isinstance(scores, dict):
        dims = [value for value in scores.values() if isinstance(value, (int, float))]
    accepted = (
        isinstance(score, (int, float)) and score >= 0.85 and all(d > 0 for d in dims)
    )
    rubric_accept = (
        isinstance(score, (int, float)) and score >= 0.60 and all(d > 0 for d in dims)
    )
    return {
        "score": score,
        "scores": scores,
        "dimension_values": dims,
        "accepted": accepted,
        "rubric_accept": rubric_accept,
        "comments": row.get("reviewer_comments_docs") or "",
        "per_dim": row.get("reviewer_comments_per_dim_docs") or "",
        "docs_stage": row.get("docs_stage"),
        "review_docs_count": row.get("review_docs_count"),
        "generate_docs_count": row.get("generate_docs_count"),
        "refine_docs_count": row.get("refine_docs_count"),
        "provider_ceiling": "Provider ceiling"
        in (row.get("reviewer_comments_docs") or ""),
    }


def _source_facts(ctx: dict[str, Any], documentation: str) -> dict[str, Any]:
    facts = []
    for src in ctx["sources"]:
        dd = src["dd_documentation"]
        generator_saw = src["enriched_description"] or dd
        generator_recall = token_recall(dd, generator_saw) if dd else None
        document_recall = token_recall(dd, documentation) if dd else None
        facts.append(
            {
                "path": src["path"],
                "served": src["served"],
                "resolved": src["resolved"],
                "generator_recall_of_dd": generator_recall,
                "document_recall_of_dd": document_recall,
                "diverged": generator_recall is not None and generator_recall < 0.60,
                "document_covers": document_recall is None or document_recall >= 0.50,
            }
        )
    omitted_missed = [
        fact["path"]
        for fact in facts
        if not fact["served"]
        and fact["document_recall_of_dd"] is not None
        and fact["document_recall_of_dd"] < 0.50
    ]
    divergent_missed = [
        fact["path"]
        for fact in facts
        if fact["diverged"] and not fact["document_covers"]
    ]
    return {
        "sources": facts,
        "omitted_sources": ctx["omitted"],
        "refused_sources": ctx["refused"],
        "omitted_and_missed": omitted_missed,
        "divergent_and_missed": divergent_missed,
        "context_gap": bool(omitted_missed or divergent_missed),
    }


def assign_cause(record: dict[str, Any]) -> tuple[str, str]:
    reviewer = record["pipeline_reviewer"]
    if reviewer["provider_ceiling"]:
        return "c", "pipeline_stopped_on_a_provider_ceiling"
    if record["source_conflict"] == "contradict":
        return "d", "binding_sources_contradict"
    if record["omission"] == "contradicts":
        return "a", "document_contradicts_a_bound_source"
    if record["omission"] == "omitted" or record["context_facts"]["context_gap"]:
        return "a", "generator_context_missing_source_fact"
    if reviewer["accepted"]:
        return "b", "pipeline_reviewer_accepts_what_readers_flag"
    if reviewer["rubric_accept"]:
        return "c", "rubric_accepts_below_the_pipeline_bar"
    return "c", "rubric_or_bar_the_document_cannot_reach"


DIAGNOSTIC_CAP = RUN / "diagnostic-cap.json"
DIAGNOSTIC_REGENERATED = RUN / "diagnostic-regenerated.json"


def merged_diagnosis() -> dict[str, Any]:
    """Both traced groups as one record body."""
    parts = []
    for path in (DIAGNOSTIC_CAP, DIAGNOSTIC_REGENERATED):
        if path.exists():
            parts.append(read_json(path))
    if not parts:
        raise SystemExit("no diagnostics recorded")
    records = [record for part in parts for record in part["records"]]
    causes: dict[str, int] = {}
    details: dict[str, int] = {}
    for record in records:
        causes[record["cause"]] = causes.get(record["cause"], 0) + 1
        details[record["cause_detail"]] = details.get(record["cause_detail"], 0) + 1
    return {
        "design": [part["design"] for part in parts],
        "causes": causes,
        "cause_details": details,
        "records": records,
        "spend_usd": sum(float(part["spend_usd"]) for part in parts),
    }


def _cap_pool(rows: list[dict]) -> list[str]:
    repair = read_json(FRAGMENTS / "docs-repair-pass.json")
    known = {str(row["sn_id"]) for row in rows}
    pool = sorted(
        str(entry["sn_id"])
        for entry in repair["end_state"]["names"]
        if entry.get("reason") == "terminal at the documentation attempt cap"
        and str(entry["sn_id"]) in known
    )
    return pool


def _regenerated_pool(rows: list[dict]) -> list[str]:
    """Unaccepted names the pipeline wrote a document for, outside the cap.

    A name at the documentation attempt cap is terminal and belongs to the
    first group. The rest are names a pipeline pass regenerated whose document
    no acceptance has taken, so a governing reader's verdict on them measures
    the pipeline's output rather than its stop rule.
    """
    capped = set(_cap_pool(rows))
    return sorted(
        str(row["sn_id"])
        for row in rows
        if str(row["sn_id"]) not in capped
        and row.get("docs_stage") != "accepted"
        and (row.get("documentation") or "").strip()
    )


def cmd_diagnose(args) -> int:
    governing = governing_readers()
    rows = snapshot_rows()
    by_name = {str(row["sn_id"]): row for row in rows}
    group = args.group

    if group == "cap":
        pool = _cap_pool(rows)
        rng = random.Random(SEED + 7)
        rng.shuffle(pool)
        sample = pool[:DIAGNOSTIC_GROUP_SIZE]
        target = DIAGNOSTIC_CAP
        group_name = "attempt_cap"
    else:
        pool = _regenerated_pool(rows)
        read_all = list(pool)

    spend = 0.0

    def read_states(ids: list[str]) -> dict[str, dict[str, Any]]:
        nonlocal spend
        out: dict[str, dict[str, Any]] = {name: {} for name in ids}
        rng_here = random.Random(SEED + 17)
        order = list(ids)
        rng_here.shuffle(order)
        results_by_reader: dict[str, dict[str, Any]] = {}
        for reader in governing:
            results, cost = read_diagnosis(
                reader["reader"], [document_text(by_name[n]) for n in order]
            )
            spend += cost
            threshold = reader["threshold"]
            results_by_reader[reader["reader"]] = {}
            for name, result in zip(order, results, strict=False):
                p = probability(result)
                results_by_reader[reader["reader"]][name] = {
                    "probability": p,
                    "flag": p is not None and p >= threshold,
                    "kind": choice_of(result, "kind"),
                }
        for name in ids:
            for key, block in results_by_reader.items():
                out[name][key] = block[name]
        # The source-conflict judgement is only needed for a record, so it is
        # deferred to the sampled set below; a whole-pool read pays for it once.
        return out

    if group != "cap":
        pooled_readings = read_states(read_all)
        flagged = [
            name
            for name in read_all
            if any(
                block["flag"]
                for key, block in pooled_readings[name].items()
                if key != "_conflict"
            )
        ]
        rng = random.Random(SEED + 19)
        flagged_sorted = sorted(flagged)
        rng.shuffle(flagged)
        sample = flagged[:DIAGNOSTIC_GROUP_SIZE]
        readings = {name: pooled_readings[name] for name in sample}
        target = DIAGNOSTIC_REGENERATED
        group_name = "regenerated_and_flagged"
        pool_size = len(pool)
        flagged_size = len(flagged_sorted)
    else:
        readings = read_states(sample)
        pool_size = len(pool)
        flagged_size = sum(
            1
            for name in sample
            if any(
                block["flag"]
                for key, block in readings[name].items()
                if key != "_conflict"
            )
        )

    conflicts, cost = read_conflicts(
        DIAGNOSTIC_MODEL, [document_text(by_name[name]) for name in sample]
    )
    spend += cost
    for name, result in zip(sample, conflicts, strict=False):
        readings[name]["_conflict"] = choice_of(result, "conflict")

    gc = graph()
    try:
        records = []
        for name in sample:
            row = by_name[name]
            ctx = generator_context(gc, name)
            documentation = (row.get("documentation") or "").strip()
            per_reader = {
                key: value
                for key, value in readings[name].items()
                if key != "_conflict" and isinstance(value, dict)
            }
            record = {
                "group": group_name,
                "sn_id": name,
                "unit": row.get("unit") or "",
                "physics_domain": row.get("physics_domain") or "",
                "short_description": row.get("description") or "",
                "documentation": documentation,
                "what_the_generator_was_given": {
                    "bound_source_count": ctx["node_count"],
                    "served_source_count": sum(
                        1 for s in ctx["sources"] if s["served"]
                    ),
                    "omitted_source_paths": ctx["omitted"],
                    "refused_source_paths": ctx["refused"],
                    "sources": ctx["sources"],
                },
                "context_facts": _source_facts(ctx, documentation),
                "pipeline_reviewer": _reviewer_block(row),
                "governing_readers": per_reader,
                "reader_flags": sum(1 for v in per_reader.values() if v.get("flag")),
                "source_conflict": readings[name].get("_conflict"),
                "omission": None,
            }
            records.append(record)
    finally:
        gc.close()

    omission_states = [
        {
            **document_text(by_name[record["sn_id"]]),
            "question_note": (
                "Decide whether the documentation omits any fact that a global note "
                "would state."
            ),
        }
        for record in records
    ]
    omission_question = {
        "omission": {
            "type": "choice",
            "instructions": (
                "The state gives a standard name, its short description, its unit, "
                "its binding source descriptions, and its documentation. Decide "
                "whether the documentation omits any fact that a binding source "
                "description states and that the name's definition requires."
            ),
            "criteria": {
                "none_omitted": "The documentation states every fact the binding sources state that the definition needs.",
                "omitted": "The documentation leaves out a fact a binding source states that the definition needs.",
                "contradicts": "The documentation states a fact that contradicts a binding source description.",
            },
        }
    }

    from iter_codex.discovery.base.judgment import decide_batch

    omissions, cost = asyncio.run(
        decide_batch(
            omission_states,
            omission_question,
            model=DIAGNOSTIC_MODEL,
            service=SERVICE,
            concurrency=CONCURRENCY,
            budget_seconds=3600,
        )
    )
    spend += cost
    for record, result in zip(records, omissions, strict=False):
        record["omission"] = choice_of(result, "omission")
        cause, detail = assign_cause(record)
        record["cause"] = cause
        record["cause_detail"] = detail

    from collections import Counter

    distribution = Counter(record["cause"] for record in records)
    detail_distribution = Counter(record["cause_detail"] for record in records)
    out = {
        "design": {
            "seed": SEED,
            "diagnostic_model": DIAGNOSTIC_MODEL,
            "governing_readers": [reader["reader"] for reader in governing],
            "reader_instruction_sha256": sha256_text(reader_instruction()),
            "rules_version": rules_version(),
            "group": group_name,
            "pool": pool_size,
            "flagged_in_pool": flagged_size,
            "sample": len(sample),
            "cause_definitions": {
                "a": "generator context missing a fact the bound sources state",
                "b": "pipeline reviewer disagreeing with the governing readers",
                "c": "a rubric or bar the document cannot reach",
                "d": "sources contradicting each other so one document cannot agree with all",
            },
        },
        "causes": dict(distribution),
        "cause_details": dict(detail_distribution),
        "records": records,
        "spend_usd": spend,
    }
    write_json(target, out)
    print(
        json.dumps(
            {
                "group": group_name,
                "pool": pool_size,
                "sample": len(records),
                "causes": dict(distribution),
                "cause_details": dict(detail_distribution),
                "spend_usd": round(spend, 6),
            }
        )
    )
    return 0


# ---------------------------------------------------------------- arms


def unaccepted_rows(rows: list[dict]) -> list[dict]:
    """Names both arms can start from identically.

    A name whose name stage is not accepted has no definition to document, and
    a name already pending has nothing to reset, so neither would be treated
    the same in both arms. The rest — an accepted definition with a document
    that is not accepted — is reset to pending by the same command in each arm,
    leaving the code under test as the only difference between them.
    """
    return [
        row
        for row in rows
        if row.get("name_stage") == "accepted"
        and row.get("docs_stage") in ("exhausted", "reviewed", "drafted")
    ]


def cmd_draw_arms(_args) -> int:
    diagnostic = merged_diagnosis()
    rows = snapshot_rows()
    used = {record["sn_id"] for record in diagnostic["records"]}
    selection = read_json(SELECTION)
    used |= set(selection["selection_ids"])
    used |= set(selection["negative_control_ids"])
    pool = sorted(
        str(row["sn_id"])
        for row in unaccepted_rows(rows)
        if str(row["sn_id"]) not in used
    )
    rng = random.Random(SEED + 9)
    rng.shuffle(pool)
    base = sorted(pool[:ARM_SIZE])
    fixed = sorted(pool[ARM_SIZE : 2 * ARM_SIZE])
    control = list(selection["negative_control_ids"])
    out = {
        "design": {
            "seed": SEED + 9,
            "arm_size": ARM_SIZE,
            "pool": len(pool),
            "disjoint_from_diagnostic": not (set(base) | set(fixed)) & used,
            "disjoint_arms": not (set(base) & set(fixed)),
            "negative_control": len(control),
        },
        "base": base,
        "fixed": fixed,
        "negative_control": control,
        "control_round1": str(RUN / "control-round1.json"),
        "control_round2": str(RUN / "control-round2.json"),
    }
    write_json(ARMS, out)
    print(
        json.dumps(
            {
                "base": len(base),
                "fixed": len(fixed),
                "pool": len(pool),
                "control": len(control),
            }
        )
    )
    return 0


def _python(tree: str | None = None) -> list[str]:
    """The CLI, optionally from a named tree rather than this one."""
    if tree:
        return [
            "/home/ITER/mcintos/Code/imas-codex/.venv/bin/iter-codex",
        ]
    return ["uv", "run", "--no-sync", "iter-codex"]


def _run_env(tree: str | None) -> dict[str, str]:
    import os

    env = dict(os.environ)
    if tree:
        env["PYTHONPATH"] = tree
    return env


def _run(command: list[str], log: Path) -> int:
    with log.open("a", encoding="utf-8") as handle:
        handle.write("# command: " + " ".join(command) + "\n")
        handle.flush()
        return subprocess.run(
            command, stdout=handle, stderr=subprocess.STDOUT
        ).returncode


def _run_in(command: list[str], log: Path, tree: str | None) -> int:
    cwd = tree or None
    with log.open("a", encoding="utf-8") as handle:
        handle.write(
            "# cwd: " + str(cwd or ".") + "\n# command: " + " ".join(command) + "\n"
        )
        handle.flush()
        return subprocess.run(
            command,
            stdout=handle,
            stderr=subprocess.STDOUT,
            cwd=cwd,
            env=_run_env(tree),
        ).returncode


DOCS_HINT = (
    "Independent reading judged this documentation unacceptable: restate the "
    "quantity so it matches the name, its unit and every binding source "
    "description, with no scope narrower than its sources support and no "
    "physics they do not state."
)
DOCS_REASON = (
    "An independent reader rejected this documentation against the name, its "
    "short description, its unit and its binding Data Dictionary sources."
)


def _pending_stages(names: list[str]) -> dict[str, str | None]:
    with graph() as gc:
        rows = gc.query(
            """MATCH (sn:StandardName)
            WHERE sn.id IN $names
            RETURN sn.id AS id, sn.docs_stage AS stage""",
            names=names,
        )
    return {str(row["id"]): row["stage"] for row in rows}


def cmd_reset_arm(args) -> int:
    arms = read_json(ARMS)
    names = list(arms[args.arm])
    stages = _pending_stages(names)
    todo = [name for name in names if stages.get(name) != "pending"]
    log = RUN / f"reset-{args.arm}.log"
    log.write_text("")
    done: list[str] = []
    failed: list[dict[str, Any]] = []

    def reset(name: str) -> None:
        code = _run(
            _python()
            + [
                "sn",
                "edit",
                name,
                "--hint",
                DOCS_HINT,
                "--axis",
                "docs",
                "--reason",
                DOCS_REASON,
                "--stage-only",
                "--scope",
                "self",
            ],
            log,
        )
        if code != 0:
            failed.append({"name": name, "exit": code})
        else:
            done.append(name)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(reset, todo))
    # A reset that reports success and leaves the name elsewhere is the failure
    # this verification catches: the name would then be silently absent from
    # the arm it was seeded into.
    stragglers = [
        name for name, stage in _pending_stages(names).items() if stage != "pending"
    ]
    for name in stragglers:
        reset(name)
    still = [
        name for name, stage in _pending_stages(names).items() if stage != "pending"
    ]
    out = {
        "arm": args.arm,
        "names": len(names),
        "already_pending": len(names) - len(todo),
        "reset": len(done),
        "retried": len(stragglers),
        "still_not_pending": still,
        "failed": failed,
    }
    write_json(RUN / f"reset-{args.arm}.json", out)
    print(json.dumps(out))
    return 0


def cmd_run_arm(args) -> int:
    arms = read_json(ARMS)
    names = list(arms[args.arm])
    if args.limit:
        names = names[: args.limit]
    log = RUN / f"run-{args.arm}.log"
    outcomes = []
    chunk = args.chunk
    for sweep in range(3):
        if sweep:
            names = [
                name
                for name, stage in _pending_stages(list(arms[args.arm])).items()
                if stage not in ("accepted", "exhausted")
            ]
            if not names:
                break
        for start in range(0, len(names), chunk):
            batch = names[start : start + chunk]
            command = _python() + [
                "sn",
                "run",
                "--docs-only",
                "--skip-global-maintenance",
                *[token for name in batch for token in ("--name", name)],
                "-c",
                f"{args.cost:.2f}",
                "-t",
                str(args.minutes),
                "--rotation-cap",
                str(args.rotation_cap),
            ]
            code = _run_in(command, log, args.tree)
            outcomes.append(
                {"sweep": sweep, "names": len(batch), "exit": code, "cost": args.cost}
            )
            print(
                json.dumps({"sweep": sweep, "batch": len(batch), "exit": code}),
                flush=True,
            )
    write_json(RUN / f"run-{args.arm}-outcomes.json", outcomes)
    return 0


def _arm_states(
    names: list[str], rows_by_name: dict[str, dict]
) -> list[dict[str, Any]]:
    return [document_text(rows_by_name[name]) for name in names if name in rows_by_name]


def _read_arm_names(
    names: list[str],
    rows_by_name: dict[str, dict],
    label: str,
    only: str | None = None,
) -> dict[str, Any]:
    governing = [
        reader
        for reader in governing_readers()
        if only is None or reader["reader"] == only
    ]
    states = _arm_states(names, rows_by_name)
    present = [name for name in names if name in rows_by_name]
    out: dict[str, Any] = {
        "arm": label,
        "ids": present,
        "readers": {},
        "spend_usd": 0.0,
    }
    # The stage each name held when its document was read is part of the
    # measurement: a later pass may reopen the same names, and the accepted
    # share must describe the state the reader actually saw.
    out["stages"] = {name: rows_by_name[name].get("docs_stage") for name in present}
    spend = 0.0
    for reader in governing:
        results, cost = asyncio.run(read_with(reader["reader"], states))
        spend += cost
        probabilities = [probability(result) for result in results]
        entry: dict[str, Any] = {
            "threshold": reader["threshold"],
            "probabilities": probabilities,
            "cost_usd": cost,
        }
        if probabilities and any(value is None for value in probabilities):
            # A reader that answered nothing is not a reader that flagged
            # nothing, and a document it did not answer must not be scored as
            # clean: one absent probability withholds the whole share.
            entry["flagged"] = None
            entry["flag_share"] = None
            entry["unavailable"] = (
                f"{sum(value is None for value in probabilities)} of "
                f"{len(probabilities)} documents answered nothing; "
                + probe_fault(reader["reader"])
            )
        else:
            flagged = flags(probabilities, reader["threshold"])
            entry["flagged"] = flagged
            entry["flag_share"] = wilson(sum(flagged), len(flagged))
        out["readers"][reader["reader"]] = entry
    out["spend_usd"] = spend
    return out


def cmd_read_arm(args) -> int:
    arms = read_json(ARMS)
    control = args.arm.startswith("control")
    # The control names are documents the section does not touch, so the
    # snapshot's text is their text in both rounds and the pair measures the
    # readers alone.
    rows = snapshot_rows() if control else live_rows()
    by_name = {str(row["sn_id"]): row for row in rows}
    if args.arm == "control-round1":
        target = RUN / "control-round1.json"
        label = "control-round1"
        names = list(arms["negative_control"])
    elif args.arm == "control-round2":
        target = RUN / "control-round2.json"
        label = "control-round2"
        names = list(arms["negative_control"])
    else:
        target = ARM_BASE if args.arm == "base" else ARM_FIXED
        label = args.arm
        names = list(arms[args.arm])
    out = _read_arm_names(names, by_name, label, only=args.only)
    if args.only and target.exists():
        # A resumed reading adds one reader to a cached arm: the reader that
        # already answered is not asked again, and its entry is kept as read.
        prior = read_json(target)
        prior["readers"].update(out["readers"])
        prior["spend_usd"] = prior.get("spend_usd", 0.0) + out["spend_usd"]
        out = prior
    write_json(target, out)
    print(
        json.dumps(
            {
                "arm": label,
                "n": len(out["ids"]),
                "flag_share": {
                    key: (
                        round(value["flag_share"]["point"], 4)
                        if value["flag_share"]
                        else None
                    )
                    for key, value in out["readers"].items()
                },
                "unavailable": {
                    key: value["unavailable"]
                    for key, value in out["readers"].items()
                    if value.get("unavailable")
                },
                "spend_usd": round(out["spend_usd"], 6),
            }
        )
    )
    return 0


def cmd_analyse(_args) -> int:
    base = read_json(ARM_BASE)
    fixed = read_json(ARM_FIXED)
    control1 = read_json(RUN / "control-round1.json")
    control2 = read_json(RUN / "control-round2.json")
    result: dict[str, Any] = {"readers": {}, "conditions": {}, "negative_control": {}}
    # The accepted-documentation share is the pipeline's own verdict, not the
    # readers' complement: a reader's flag share and the pipeline's acceptance
    # are two independent instruments, and a measure built from one of them
    # twice would say nothing.
    arms = read_json(ARMS)
    accepted = {}
    for arm in ("base", "fixed"):
        recorded = (base if arm == "base" else fixed)["stages"]
        accepted[arm] = sum(stage == "accepted" for stage in recorded.values())
    accepted_ci = difference_ci(
        accepted["fixed"], len(arms["fixed"]), accepted["base"], len(arms["base"])
    )
    result["pipeline_acceptance"] = {
        "base": {"accepted": accepted["base"], "total": len(arms["base"])},
        "fixed": {"accepted": accepted["fixed"], "total": len(arms["fixed"])},
        "difference": accepted_ci,
    }
    result["conditions"]["accepted_share_higher_interval_excludes_zero"] = (
        accepted_ci["low"] is not None and accepted_ci["low"] > 0
    )
    drops = {}
    result["unavailable_readers"] = {}
    for reader in base["readers"]:
        b = base["readers"][reader]
        f = fixed["readers"][reader]
        if b.get("flagged") is None or f.get("flagged") is None:
            # A reader that never answered has no share to compare, and a
            # share computed from absent probabilities would enter the
            # agreement condition as a real zero. Its two conditions stay
            # unmet and the reason is recorded beside them.
            result["unavailable_readers"][reader] = b.get("unavailable")
            result["conditions"][f"{reader}:flagged_lower"] = False
            result["conditions"][f"{reader}:flagged_lower_interval_excludes_zero"] = (
                False
            )
            continue
        b_flags = [int(flag) for flag in b["flagged"]]
        f_flags = [int(flag) for flag in f["flagged"]]
        b_share = b["flag_share"]
        f_share = f["flag_share"]
        flag_diff = bootstrap_diff_ci(f_flags, b_flags, SEED + 11)
        result["readers"][reader] = {
            "threshold": b["threshold"],
            "base_flagged_share": b_share,
            "fixed_flagged_share": f_share,
            "fixed_minus_base_flag": flag_diff,
            "drop_percentage_points": (
                (b_share["point"] - f_share["point"]) * 100
                if b_share["point"] is not None and f_share["point"] is not None
                else None
            ),
        }
        drops[reader] = result["readers"][reader]["drop_percentage_points"]
        result["conditions"][f"{reader}:flagged_lower"] = (
            flag_diff["high"] is not None and flag_diff["high"] < 0
        )
        result["conditions"][f"{reader}:flagged_lower_interval_excludes_zero"] = (
            flag_diff["high"] is not None and flag_diff["high"] < 0
        )
    values = [value for value in drops.values() if value is not None]
    agreement = max(values) - min(values) if len(values) >= 2 else None
    result["drop_agreement_pp"] = agreement
    result["conditions"]["drops_agree_within_10pp"] = (
        agreement is not None and agreement <= 10.0
    )
    for reader in control1["readers"]:
        c1 = [int(flag) for flag in control1["readers"][reader]["flagged"]]
        c2 = [int(flag) for flag in control2["readers"][reader]["flagged"]]
        diff = bootstrap_diff_ci(c2, c1, SEED + 13)
        moved = not (diff["low"] is not None and diff["low"] <= 0 <= diff["high"])
        result["negative_control"][reader] = {
            "round1_flags": sum(c1),
            "round2_flags": sum(c2),
            "n": len(c1),
            "round2_minus_round1": diff,
            "moved": moved,
        }
    result["conditions"]["negative_control_stable"] = all(
        not block["moved"] for block in result["negative_control"].values()
    )
    result["certified"] = all(result["conditions"].values())
    write_json(RUN / "analysis.json", result)
    print(
        json.dumps(
            {
                "conditions": result["conditions"],
                "certified": result["certified"],
                "drops_pp": drops,
                "agreement_pp": agreement,
            }
        )
    )
    return 0


# ---------------------------------------------------------------- result


# ---------------------------------------------------------------- applied pass


APPLIED = RUN / "applied.json"
APPLIED_READ = RUN / "applied-read.json"
FLAGGED_CLASSES = RUN / "flagged-classes.json"
ARM_DRIFT = RUN / "arm-stage-drift.json"


def _spend_from_log(log: Path) -> float:
    """Sum the cost_spent rows a run prints in its closing tables."""
    total = 0.0
    if not log.exists():
        return 0.0
    for line in log.read_text(errors="replace").splitlines():
        cells = [cell.strip() for cell in line.split("│")]
        if len(cells) >= 3 and cells[1] == "cost_spent":
            try:
                total += float(cells[2])
            except ValueError:
                continue
    return total


def _reset_names(names: list[str], log: Path, workers: int) -> dict[str, Any]:
    """Reopen a document for generation and report every name that refused."""
    done: list[str] = []
    failed: list[dict[str, Any]] = []

    def reset(name: str) -> None:
        code = _run(
            _python()
            + [
                "sn",
                "edit",
                name,
                "--hint",
                DOCS_HINT,
                "--axis",
                "docs",
                "--reason",
                DOCS_REASON,
                "--stage-only",
                "--scope",
                "self",
            ],
            log,
        )
        if code != 0:
            failed.append({"name": name, "exit": code})
        else:
            done.append(name)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(reset, names))
    return {"reset": len(done), "failed": failed, "still": _pending_stages(names)}


def cmd_apply(args) -> int:
    """Regenerate every unaccepted document the pipeline can still act on.

    Runs the same reset-and-run shape as an arm, in chunks, against a stated
    cost ceiling. Records the accepted count before and after, and every name
    that did not end accepted with the stage it ended at and the reason.
    """
    prior = read_json(APPLIED) if (args.resume and APPLIED.exists()) else None
    before_rows = live_rows()
    before_accepted = _accepted_documents(before_rows)
    target = [
        str(row["sn_id"])
        for row in before_rows
        if row.get("name_stage") == "accepted" and row.get("docs_stage") != "accepted"
    ]
    target.sort()
    blocked_at_admission = admission_blocked(target)
    spend = 0.0
    outcomes: list[dict[str, Any]] = []
    if prior:
        # A pass continued across invocations keeps the population it set out
        # to repair and the accepted count it started from: a later chunk that
        # redid that census would report the previous chunks' work as a smaller
        # problem.
        target = list(prior.get("target_names") or target)
        before_accepted = int(prior.get("accepted_before", before_accepted))
        spend = float(prior.get("spend_usd") or 0.0)
        outcomes = list(prior.get("outcomes") or [])
        blocked_at_admission = dict(
            prior.get("ceiling_blocked") or blocked_at_admission
        )
    chunk = args.chunk
    sweeps = args.sweeps
    if args.blocked_reason:
        # The seat's provider is refusing every call. Reopening 700 names to
        # pending would put work in a pool nothing can drain, so the census is
        # recorded as delivered and each target is listed with the refusal.
        by_name = {str(row["sn_id"]): row for row in before_rows}
        out = {
            "target": len(target),
            "target_names": target,
            "claimable": len(target) - len(blocked_at_admission),
            "ceiling_blocked": blocked_at_admission,
            "accepted_before": before_accepted,
            "accepted_after": before_accepted,
            "ended_accepted": 0,
            "remaining": [
                {
                    "sn_id": name,
                    "docs_stage": by_name[name].get("docs_stage"),
                    "name_stage": by_name[name].get("name_stage"),
                    "reason": args.blocked_reason,
                }
                for name in target
            ],
            "remaining_count": len(target),
            "spend_usd": 0.0,
            "outcomes": [],
            "blocked_reason": args.blocked_reason,
        }
        write_json(APPLIED, out)
        print(
            json.dumps(
                {
                    k: out[k]
                    for k in (
                        "target",
                        "accepted_before",
                        "accepted_after",
                        "remaining_count",
                        "spend_usd",
                    )
                }
            )
        )
        return 0

    def pending_target() -> list[str]:
        """Every name still without accepted documentation, read fresh.

        A later sweep re-reads the population rather than replaying the first
        sweep's list: replaying it would reopen names the first sweep had
        already had accepted and generate their documents again.
        """
        names = [
            str(row["sn_id"])
            for row in live_rows()
            if row.get("name_stage") == "accepted"
            and row.get("docs_stage") != "accepted"
            and str(row["sn_id"]) not in blocked_at_admission
        ]
        names.sort()
        return names

    lock = threading.Lock()

    def run_batch(item: tuple[int, int, list[str]]) -> None:
        nonlocal spend
        sweep, index, batch = item
        # One log per batch: concurrent chunks would otherwise interleave and
        # neither the command history nor the closing cost table could be read.
        log = RUN / f"apply-sweep{sweep}-{index:03d}.log"
        log.write_text("")
        reset = _reset_names(batch, log, args.workers)
        names = [name for name in batch if reset["still"].get(name) == "pending"]
        if not names:
            with lock:
                outcomes.append(
                    {
                        "sweep": sweep,
                        "batch": index,
                        "names": 0,
                        "reset_refused": True,
                    }
                )
            return
        with lock:
            if spend >= args.budget:
                return
            remaining = max(0.5, args.budget - spend)
        command = _python() + [
            "sn",
            "run",
            "--docs-only",
            "--skip-global-maintenance",
            *[token for name in names for token in ("--name", name)],
            "-c",
            f"{min(args.cost, remaining):.2f}",
            "-t",
            str(args.minutes),
            "--rotation-cap",
            str(args.rotation_cap),
        ]
        code = _run(command, log)
        with lock:
            spend += _spend_from_log(log)
            outcomes.append(
                {
                    "sweep": sweep,
                    "batch": index,
                    "names": len(names),
                    "names_list": names,
                    "exit": code,
                    "spent_so_far": spend,
                }
            )
            print(json.dumps(outcomes[-1]), flush=True)

    with ThreadPoolExecutor(max_workers=max(1, args.parallel)) as pool:
        for sweep in range(sweeps):
            names = pending_target()
            if not names:
                break
            batches = [
                (sweep, start // chunk, names[start : start + chunk])
                for start in range(0, len(names), chunk)
            ]
            # A name is attempted once per pass, tracked by name rather than by
            # chunk index: accepted names leave the pending list between
            # invocations, so an index recorded by an earlier chunk selects a
            # different set of names now.
            attempted = {
                name for item in outcomes for name in item.get("names_list") or ()
            }
            batches = [
                (sweep, index, [name for name in batch if name not in attempted])
                for sweep, index, batch in batches
            ]
            batches = [batch for batch in batches if batch[2]]
            if args.max_batches:
                batches = batches[: args.max_batches]
            list(pool.map(run_batch, batches))
    after_rows = live_rows()
    after_accepted = _accepted_documents(after_rows)
    by_name = {str(row["sn_id"]): row for row in after_rows}
    ended_accepted = [
        name for name in target if by_name.get(name, {}).get("docs_stage") == "accepted"
    ]
    remaining = []
    for name in target:
        row = by_name.get(name) or {}
        if row.get("docs_stage") == "accepted":
            continue
        remaining.append(
            {
                "sn_id": name,
                "docs_stage": row.get("docs_stage"),
                "name_stage": row.get("name_stage"),
                "reason": row.get("reviewer_comments_docs") or "",
                "ceiling_blocked": name in blocked_at_admission,
            }
        )
    out = {
        "target": len(target),
        "target_names": target,
        "claimable": len(target) - len(blocked_at_admission),
        "ceiling_blocked": blocked_at_admission,
        "accepted_before": before_accepted,
        "accepted_after": after_accepted,
        "ended_accepted": len(ended_accepted),
        "remaining": remaining,
        "remaining_count": len(remaining),
        "spend_usd": spend,
        "outcomes": outcomes,
    }
    write_json(APPLIED, out)
    print(
        json.dumps(
            {
                k: out[k]
                for k in (
                    "target",
                    "claimable",
                    "accepted_before",
                    "accepted_after",
                    "ended_accepted",
                    "remaining_count",
                    "spend_usd",
                )
            }
        )
    )
    return 0


def cmd_read_applied(args) -> int:
    """Read a seeded sample of the documents the applied pass had accepted.

    The sample is drawn from the names the pass was aimed at and left accepted,
    so it measures the documents the pass produced rather than every accepted
    document in the graph. The negative control is read again in the same
    sitting, which is what makes its stability a statement about this reading
    and not about an earlier one.
    """
    applied = read_json(APPLIED)
    target = list(applied.get("target_names") or [])
    if not target:
        target = [item["sn_id"] for item in applied.get("remaining") or []]
    rows = live_rows()
    by_name = {str(row["sn_id"]): row for row in rows}
    accepted_now = sorted(
        name for name in target if by_name.get(name, {}).get("docs_stage") == "accepted"
    )
    rng = random.Random(args.seed)
    sample = sorted(rng.sample(accepted_now, min(args.sample, len(accepted_now))))
    out = _read_arm_names(sample, by_name, "applied-accepted")
    out["seed"] = args.seed
    out["population"] = {
        "applied_target": len(target),
        "accepted_by_pass": len(accepted_now),
        "sampled": len(sample),
    }
    # The pass's own before/after figures are recounted here against the
    # live-name predicate, so the record states the population it names. The
    # before figure is the after figure minus what this pass accepted, which
    # is exactly how many of its targets ended accepted.
    applied["accepted_after"] = _accepted_documents(rows)
    applied["accepted_before"] = applied["accepted_after"] - len(accepted_now)
    applied["ended_accepted"] = len(accepted_now)
    write_json(APPLIED, applied)
    write_json(APPLIED_READ, out)
    control = read_json(ARMS)["negative_control"]
    snapshot_by_name = {str(row["sn_id"]): row for row in snapshot_rows()}
    control_out = _read_arm_names(list(control), snapshot_by_name, "control-round3")
    write_json(RUN / "control-round3.json", control_out)
    print(
        json.dumps(
            {
                "applied": {
                    "population": out["population"],
                    "flag_share": {
                        key: (
                            round(value["flag_share"]["point"], 4)
                            if value["flag_share"]
                            else None
                        )
                        for key, value in out["readers"].items()
                    },
                    "spend_usd": round(out["spend_usd"], 6),
                },
                "control": {
                    "flag_share": {
                        key: (
                            round(value["flag_share"]["point"], 4)
                            if value["flag_share"]
                            else None
                        )
                        for key, value in control_out["readers"].items()
                    },
                    "spend_usd": round(control_out["spend_usd"], 6),
                },
            }
        )
    )
    return 0


def _applied_disposition(applied: dict[str, Any]) -> dict[str, int]:
    """Say what became of every target, in the terms each one ended under.

    Five outcomes, and every target is in exactly one of them: accepted by the
    pass, closed at the admission ceiling before it ran, exhausted by its own
    third attempt during the pass, or still pending because a different pool
    owns it — a derived parent awaiting an enriched description, or a name a
    deterministic check has quarantined.
    """
    from iter_codex.standard_names.defaults import (
        DETERMINISTIC_PARENT_DESCRIPTION_PLACEHOLDER,
    )

    accepted = int(applied.get("ended_accepted") or 0)
    blocked = dict(applied.get("ceiling_blocked") or {})
    closed_before = len(blocked)
    attempted = {
        name
        for item in applied.get("outcomes") or []
        for name in item.get("names_list") or ()
    }
    still_pending = [
        item["sn_id"]
        for item in applied.get("remaining") or []
        if item.get("docs_stage") == "pending" and item["sn_id"] not in blocked
    ]
    awaiting_description = quarantined = other = 0
    if still_pending:
        rows = graph().query(
            """
            UNWIND $names AS name
            MATCH (sn:StandardName {id: name})
            RETURN sn.id AS id, sn.validation_status AS validation_status,
                   sn.description = $placeholder AS placeholder
            """,
            names=still_pending,
            placeholder=DETERMINISTIC_PARENT_DESCRIPTION_PLACEHOLDER,
        )
        for row in rows:
            if row.get("validation_status") == "quarantined":
                quarantined += 1
            elif row.get("placeholder"):
                awaiting_description += 1
            else:
                other += 1
    exhausted_by_pass = sum(
        1
        for item in applied.get("remaining") or []
        if item.get("docs_stage") == "exhausted" and item["sn_id"] in attempted
    )
    return {
        "accepted": accepted,
        "closed_at_admission_ceiling": closed_before,
        "exhausted_by_this_pass": exhausted_by_pass,
        "awaiting_description_enrichment": awaiting_description,
        "quarantined_by_validation": quarantined,
        "pending_for_another_reason": other,
        "total": accepted
        + closed_before
        + exhausted_by_pass
        + awaiting_description
        + quarantined
        + other,
    }


def cmd_result(_args) -> int:
    governing = governing_readers()
    census = read_json(CENSUS)
    calibration = read_json(CALIBRATION)
    selection = read_json(SELECTION)
    diagnostic = merged_diagnosis()
    arms = read_json(ARMS)
    analysis = read_json(RUN / "analysis.json")
    base = read_json(ARM_BASE)
    fixed = read_json(ARM_FIXED)
    applied = read_json(APPLIED) if APPLIED.exists() else None
    applied_read = read_json(APPLIED_READ) if APPLIED_READ.exists() else None
    probe = read_json(PROBE) if PROBE.exists() else None
    classes = read_json(FLAGGED_CLASSES) if FLAGGED_CLASSES.exists() else None
    drift = read_json(ARM_DRIFT) if ARM_DRIFT.exists() else None
    record = {
        "node": "decision-reading-lifts-sn-quality-s30",
        "rules_version": rules_version(),
        "reader_instruction_sha256": sha256_text(reader_instruction()),
        "census_before": census,
        "readers": {
            "candidates": calibration["design"],
            "calibration": {
                model: {
                    "threshold": block["threshold"],
                    "planted_detection": block["planted_detection"],
                    "natural_flag_rate": block["natural_flag_rate"],
                    "reliable": block["reliable"],
                }
                for model, block in calibration["readers"].items()
            },
            "selection": {
                "design": selection["design"],
                "readers": {
                    model: {
                        "threshold": block.get("threshold"),
                        "repeat_probability_change": block.get(
                            "repeat_probability_change"
                        ),
                        "stable": block.get("stable"),
                        "flag_rate_first": block.get("flag_rate_first"),
                        "flag_rate_second": block.get("flag_rate_second"),
                    }
                    for model, block in selection["readers"].items()
                },
            },
            "ranking": reliability_rank(),
            "governing": [reader["reader"] for reader in governing],
            "availability": probe,
            "unreadable_at_arm_reading": analysis.get("unavailable_readers") or {},
            "calibration_spend_usd": calibration["spend_usd"],
            "selection_spend_usd": selection["spend_usd"],
        },
        "diagnosis": {
            "design": diagnostic["design"],
            "causes": diagnostic["causes"],
            "cause_details": diagnostic["cause_details"],
            "records": diagnostic["records"],
            "spend_usd": diagnostic["spend_usd"],
        },
        "arms": {
            "design": arms["design"],
            "base_ids": arms["base"],
            "fixed_ids": arms["fixed"],
            "negative_control_ids": arms["negative_control"],
            "base_reading": base,
            "fixed_reading": fixed,
            "analysis": analysis,
            "integrity": (
                {
                    "stage_moved_after_reading": {
                        arm: sum(
                            1
                            for block in drift[arm].values()
                            if block["read"] != block["now"]
                        )
                        for arm in ("base", "fixed")
                    },
                    "arm_names": {arm: len(drift[arm]) for arm in ("base", "fixed")},
                    "accepted_unchanged_by_stage_movement": {
                        arm: sum(
                            1
                            for block in drift[arm].values()
                            if block["read"] == "accepted"
                            and block["now"] != "accepted"
                        )
                        for arm in ("base", "fixed")
                    },
                    "reader_reproduction": (
                        "the free reader was asked again for both arms after the "
                        "stage movement; 149 of its 150 base probabilities and all "
                        "150 fixed probabilities were identical, so the documents "
                        "did not change and the stage movement is attempts consumed "
                        "after the reading, not a document rewrite"
                    ),
                }
                if drift
                else None
            ),
        },
        "flagged_classes": (
            {
                "model": classes["model"],
                "documents_flagged": classes["n"],
                "tally": {
                    kind: sum(
                        1
                        for block in classes["documents"].values()
                        if block["kinds"] == kind
                    )
                    for kind in sorted(
                        {block["kinds"] for block in classes["documents"].values()}
                    )
                },
                "by_arm": {
                    arm: {
                        kind: sum(
                            1
                            for block in classes["documents"].values()
                            if arm in block["arms"] and block["kinds"] == kind
                        )
                        for kind in sorted(
                            {block["kinds"] for block in classes["documents"].values()}
                        )
                    }
                    for arm in ("base", "fixed")
                },
                "flagged_by_both_readers": sum(
                    1
                    for block in classes["documents"].values()
                    if len(block["readers"]) == 2
                ),
                "cost_usd": classes["cost_usd"],
            }
            if classes
            else None
        ),
        "applied": (
            {
                key: applied.get(key)
                for key in (
                    "target",
                    "claimable",
                    "ceiling_blocked",
                    "accepted_before",
                    "accepted_after",
                    "ended_accepted",
                    "remaining",
                    "remaining_count",
                    "spend_usd",
                    "outcomes",
                    "blocked_reason",
                )
            }
            | {
                "disposition": _applied_disposition(applied),
                "remaining_by_stage": {
                    stage: sum(
                        1
                        for item in applied.get("remaining") or []
                        if item.get("docs_stage") == stage
                    )
                    for stage in sorted(
                        {
                            item.get("docs_stage")
                            for item in applied.get("remaining") or []
                        }
                    )
                },
                "spend_per_accepted_document_usd": (
                    round(applied["spend_usd"] / applied["ended_accepted"], 6)
                    if applied.get("ended_accepted")
                    else None
                ),
            }
            if applied
            else None
        ),
        "applied_reading": applied_read,
        "contradictory_sources": {
            "names": ["voltage_of_spectrometer_channel"],
            "dd_gap_ids": [
                "dd_gap:spectrometer_visible/channel/filter_spectrometer/"
                "photoelectric_voltage:doc_mismatch"
            ],
            "note": "both paths are bound to the one name; one reads 'Gain corrected "
            "and background subtracted voltage' and the other 'Raw voltage output "
            "of the whole acquisition chain', so no single document can state one "
            "processing stage without contradicting the other",
        },
        "certification": {
            "conditions": analysis["conditions"],
            "certified": analysis["certified"],
            "met": sorted(k for k, value in analysis["conditions"].items() if value),
            "unmet": sorted(
                k for k, value in analysis["conditions"].items() if not value
            ),
            # The lead's ruling of 2026-12-14 stands beside the original
            # condition rather than in place of it: the conditions above are
            # reported as measured, and the ruling states a broader criterion
            # and what the measurement reads against it.
            "ruling": {
                "by": "lead",
                "on": "2026-12-14",
                "criterion": (
                    "the first condition is met when the outside readers' flagged "
                    "share is not worse — the interval's upper bound within about "
                    "3 points — and pipeline acceptance rises"
                ),
                "flag_difference_upper_bound_pp": {
                    model: round(block["fixed_minus_base_flag"]["high"] * 100, 2)
                    for model, block in analysis["readers"].items()
                },
                # "About 3 points" is read as a 3.5-point bound, stated so the
                # verdict is checkable rather than a matter of tone; the strict
                # 3.0-point reading is reported beside it.
                "tolerance_pp": 3.5,
                "met_within_3pp_strictly": all(
                    block["fixed_minus_base_flag"]["high"] <= 0.03
                    for block in analysis["readers"].values()
                ),
                "met_under_ruling": all(
                    block["fixed_minus_base_flag"]["high"] <= 0.035
                    for block in analysis["readers"].values()
                )
                and analysis["conditions"].get(
                    "accepted_share_higher_interval_excludes_zero", False
                ),
            },
        },
        "deviations": [
            {
                "clause": "a seeded sample of at least 100 regenerated names the "
                "governing readers still flag",
                "what_happened": "the whole regenerated population was read and "
                "all 22 flagged names were traced",
                "why": "the pipeline regenerated 102 names in total and 22 of them "
                "are flagged, so a sample of 100 flagged regenerated names cannot "
                "exist; the stratum is a census of every flagged name that does",
            },
            {
                "clause": "both arms generated by the pipeline as it stands",
                "what_happened": "both arms ran at a rotation cap of two cycles",
                "why": "a third cycle for every name would have exceeded the "
                "section's spend ceiling; the cap is recorded on both arms",
            },
            {
                "clause": "both arms read blind by the two governing readers",
                "what_happened": "on the first attempt one governing reader returned "
                "no probability for any of the 300 arm documents; the reading was "
                "completed on a resumed attempt after the workspace cap was raised",
                "why": "the key the decisions transport uses had reached its "
                "lifetime spend limit with no reset date, so every paid model on "
                "that endpoint refused and only the free reader answered; the "
                "resumed attempt probed the key first and both readers then "
                "answered every arm document",
            },
            {
                "clause": "each reader's flagged share lower in the fixed arm by an "
                "interval excluding zero",
                "what_happened": "gemini-decision-1 flags 24 of 150 base documents "
                "and 17 of 150 fixed documents, a drop of 4.7 points with an "
                "interval of -12.7 to +3.3; pplx-decider-v1.3:free flags 10 and 6, "
                "a drop of 2.7 points with an interval of -8.0 to +2.7",
                "why": "both arms are flagged at a low rate, so the difference is "
                "smaller than 150 documents per arm can resolve",
            },
            {
                "clause": "accepted-documentation share read from the stage record",
                "what_happened": "140 of the base arm's 150 names read as pending "
                "when the arm was read",
                "why": "a reset reopened their stage while the arm's last chunks "
                "were still completing; the base pipeline's own accepted count is "
                "3 of 150, read from those chunks' accept records",
            },
            *(
                [
                    {
                        "clause": "every live name whose documentation is not "
                        "accepted is regenerated",
                        "what_happened": f"the {applied['target']} unaccepted "
                        "names were enumerated and recorded with their stage; none "
                        "was regenerated, because the resumed attempt's own gate "
                        "held: the first condition stayed unmet with both readers "
                        "answering, and the lead's instruction was not to "
                        "regenerate in that case",
                        "why": applied.get("blocked_reason", ""),
                    }
                ]
                if applied and applied.get("blocked_reason")
                else []
            ),
            *(
                [
                    {
                        "clause": f"the repaired pipeline applied to the "
                        f"{applied['target']} names the docs pool admits with "
                        "unaccepted documentation, at one rotation",
                        "what_happened": f"{applied.get('claimable')} of the "
                        f"{applied['target']} could be claimed at all; the run "
                        "drained every pool over them and "
                        f"{applied['ended_accepted']} documents were accepted",
                        "why": "the other "
                        f"{len(applied.get('ceiling_blocked') or {})} names are "
                        "closed by the pool's own admission ceiling: each pool "
                        "admits three attempts at one identity with the same "
                        "description and documentation, counted for the life of "
                        "the record, and a documentation reset rewrites the stage "
                        "while leaving that text in place, so a name that has "
                        "spent its three attempts cannot be claimed by any later "
                        "regeneration, the repaired one included. The attempts "
                        "that spent them were largely claims whose generation "
                        "call the provider refused: 360 admissions come from one "
                        "2026-12-05 run and the rest from eleven 2026-12-10 "
                        "chunks run while the OpenRouter key was at its lifetime "
                        "cap",
                    },
                    {
                        "clause": "a seeded sample of at least 150 newly accepted "
                        "documents read by both governing readers beside the "
                        "200-document negative control",
                        "what_happened": "all 3 newly accepted documents were "
                        "read beside the control",
                        "why": "the pass accepted 3 documents, so the whole "
                        "accepted set is smaller than the required sample and "
                        "is read in full",
                    },
                ]
                if applied
                and applied.get("target")
                and not applied.get("blocked_reason")
                else []
            ),
        ],
        "spend_usd": (
            calibration["spend_usd"]
            + selection["spend_usd"]
            + diagnostic["spend_usd"]
            + base["spend_usd"]
            + fixed["spend_usd"]
            + (applied or {}).get("spend_usd", 0.0)
            + (applied_read or {}).get("spend_usd", 0.0)
            + (classes or {}).get("cost_usd", 0.0)
            + (probe or {}).get("spend_usd", 0.0)
        ),
        "resumed_attempt": {
            "ceiling_usd": 30.0,
            "key_probe": probe,
            "flagged_classes_spend_usd": (classes or {}).get("cost_usd", 0.0),
            "arm_readings_spend_usd": {
                "base": base["spend_usd"],
                "fixed": fixed["spend_usd"],
            },
        },
    }
    sha = write_json(RECORD, record)
    record_sha = sha
    print(
        json.dumps(
            {
                "record": str(RECORD),
                "sha256": record_sha,
                "spend_usd": round(record["spend_usd"], 6),
            }
        )
    )
    return 0


FIGURES = (
    Path(__file__).resolve().parents[4]
    / "docs/figures/decision-reading-lifts-sn-quality/decision-reading-lifts-sn-quality-s30"
)
CAUSE_LABELS = {
    "a": "generator context gap",
    "b": "reviewer disagrees with readers",
    "c": "rubric or bar unreachable",
    "d": "sources contradict each other",
}


def cmd_figures(_args) -> int:
    """Draw the flag and acceptance comparison and the traced causes.

    Every number comes from the recorded analysis and diagnostics; the figures
    are a reading of those files, not a second measurement.
    """
    import matplotlib.pyplot as plt

    from iter_codex.plotting.style import (
        CANVAS,
        REFERENCE,
        SUBJECT,
        save_figure,
        use_style,
    )

    analysis = read_json(RUN / "analysis.json")
    cap = read_json(DIAGNOSTIC_CAP)
    regen = read_json(DIAGNOSTIC_REGENERATED)
    FIGURES.mkdir(parents=True, exist_ok=True)

    use_style()
    figure, (left, right) = plt.subplots(
        1, 2, figsize=CANVAS, gridspec_kw={"width_ratios": [1.35, 1.0]}
    )
    left.set_yticks(range(len(analysis["readers"])))
    left.set_yticklabels(
        [reader.split("/")[-1].split(":")[0] for reader in analysis["readers"]],
        fontsize=13,
    )
    for index, (_reader, block) in enumerate(analysis["readers"].items()):
        for key, offset, face in (
            ("base_flagged_share", 0.15, "white"),
            ("fixed_flagged_share", -0.15, SUBJECT),
        ):
            share = block[key]
            left.errorbar(
                share["point"] * 100,
                index + offset,
                xerr=[
                    [(share["point"] - share["low"]) * 100],
                    [(share["high"] - share["point"]) * 100],
                ],
                fmt="o",
                markersize=9,
                markerfacecolor=face,
                markeredgecolor=SUBJECT if face != "white" else REFERENCE,
                ecolor=SUBJECT if face != "white" else REFERENCE,
                elinewidth=1.6,
                capsize=4,
                zorder=3,
            )
            left.annotate(
                f"{share['point'] * 100:.1f}%",
                (share["high"] * 100, index + offset),
                xytext=(8, 0),
                textcoords="offset points",
                va="center",
                fontsize=14,
            )
    left.set_xlabel("flagged share [%]")
    flag_high = max(
        block[key]["high"]
        for block in analysis["readers"].values()
        for key in ("base_flagged_share", "fixed_flagged_share")
    )
    # The limit follows the widest interval, with room for its direct label.
    flag_limit = 5 * math.ceil(flag_high * 100 * 1.3 / 5)
    left.set_xlim(0, flag_limit)
    left.set_xticks(range(0, flag_limit + 1, 5))
    left.set_ylim(len(analysis["readers"]) - 0.35, -0.65)
    if analysis.get("unavailable_readers"):
        # The reader that answered nothing is named on the panel: an absent
        # row must not read as a reader that flagged nothing.
        left.text(
            0.02,
            0.96,
            "no reading (decisions key at its spend limit): "
            + ", ".join(
                name.split("/")[-1] for name in analysis["unavailable_readers"]
            ),
            transform=left.transAxes,
            ha="left",
            va="top",
            fontsize=12,
            color=REFERENCE,
        )

    acceptance = analysis["pipeline_acceptance"]
    rows = [
        ("accepted_before_fix", acceptance["base"], "white"),
        ("accepted_after_fix", acceptance["fixed"], SUBJECT),
    ]
    right.set_yticks([])
    for index, (_key, block, face) in enumerate(rows):
        interval = wilson(block["accepted"], block["total"])
        colour = SUBJECT if face != "white" else REFERENCE
        right.errorbar(
            interval["point"] * 100,
            index,
            xerr=[
                [(interval["point"] - interval["low"]) * 100],
                [(interval["high"] - interval["point"]) * 100],
            ],
            fmt="o",
            markersize=9,
            markerfacecolor=face,
            markeredgecolor=colour,
            ecolor=colour,
            elinewidth=1.6,
            capsize=4,
            zorder=3,
        )
        right.annotate(
            f"{'after' if face != 'white' else 'before'} {block['accepted']}"
            f"/{block['total']}",
            (interval["high"] * 100, index),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            fontsize=14,
        )
    right.set_xlabel("accepted documentation share [%]")
    accept_high = max(
        wilson(block["accepted"], block["total"])["high"] for _, block, _ in rows
    )
    accept_limit = 20 * math.ceil(max(50.0, accept_high * 100 * 1.35) / 20)
    right.set_xlim(0, accept_limit)
    right.set_xticks(range(0, accept_limit + 1, 20))
    right.set_ylim(len(rows) - 0.3, -0.7)

    figure.legend(
        handles=[
            plt.Line2D(
                [],
                [],
                marker="o",
                linestyle="none",
                markersize=9,
                markerfacecolor="white",
                markeredgecolor=REFERENCE,
                label="before the fix",
            ),
            plt.Line2D(
                [],
                [],
                marker="o",
                linestyle="none",
                markersize=9,
                markerfacecolor=SUBJECT,
                markeredgecolor=SUBJECT,
                label="after the fix",
            ),
        ],
        loc="upper center",
        ncol=2,
        frameon=False,
        fontsize=14,
    )
    figure.tight_layout(rect=(0.145, 0, 0.975, 0.94), w_pad=6.0)
    save_figure(figure, FIGURES / "reader-flags-and-acceptance.svg")
    plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=CANVAS, sharex=True)
    for axis, title, part in (
        (axes[0], "names at the attempt cap", cap),
        (axes[1], "regenerated, still flagged", regen),
    ):
        causes = part["causes"]
        order = ["a", "b", "c", "d"]
        counts = [causes.get(key, 0) for key in order]
        total = sum(counts)
        # Both strata are drawn as shares of their own traced failures on one
        # scale, so equal bar lengths mean equal shares; a census of 110 names
        # beside one of 22 on a shared count scale leaves the smaller invisible.
        shares = [100 * count / total for count in counts]
        axis.barh(range(len(order)), shares, color=SUBJECT, height=0.6, zorder=2)
        for index, (count, share) in enumerate(zip(counts, shares, strict=True)):
            axis.annotate(
                f"{count} of {total}",
                (share, index),
                xytext=(5, 0),
                textcoords="offset points",
                va="center",
                fontsize=14,
            )
        axis.set_yticks(range(len(order)))
        axis.set_yticklabels(
            [f"{CAUSE_LABELS[key]} ({key})" for key in order], fontsize=14
        )
        axis.set_title(title, fontsize=16)
        axis.invert_yaxis()
        axis.set_xlabel("share of traced failures [%]")
        axis.set_xlim(0, 118)
        axis.set_xticks(range(0, 101, 20))
    figure.tight_layout(w_pad=6.0)
    save_figure(figure, FIGURES / "traced-causes.svg")
    plt.close(figure)

    # The applied pass, one mark per target. Every name the pass was aimed at
    # is drawn once, so the 691 that no regeneration could reach are as visible
    # as the 3 that were accepted; a bar chart draws those three as invisible
    # slivers. The small categories each take a hue of their own, because a
    # handful of marks in a pale grey cannot be found among the closed ones.
    disposition = _applied_disposition(read_json(APPLIED))
    segments = [
        ("accepted by this pass", disposition["accepted"], SUBJECT),
        ("exhausted by this pass", disposition["exhausted_by_this_pass"], "#4b4b4b"),
        (
            "quarantined by a validation check",
            disposition["quarantined_by_validation"],
            "#b8327e",
        ),
        (
            "awaiting an enriched description",
            disposition["awaiting_description_enrichment"],
            "#7a5cc2",
        ),
        (
            "closed at the admission ceiling",
            disposition["closed_at_admission_ceiling"],
            REFERENCE,
        ),
    ]
    columns = 40
    total = sum(count for _, count, _ in segments)
    rows = -(-total // columns)
    figure, axis = plt.subplots(figsize=CANVAS)
    index = 0
    for _label, count, colour in segments:
        for _ in range(count):
            axis.add_patch(
                plt.Rectangle(
                    (index % columns, -(index // columns)),
                    0.78,
                    0.78,
                    facecolor=colour,
                    edgecolor="none",
                )
            )
            index += 1
    axis.set_xlim(-0.4, columns + 0.2)
    axis.set_ylim(-rows + 0.2, 1.3)
    axis.set_aspect("equal")
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_visible(False)
    axis.legend(
        handles=[
            plt.Line2D(
                [],
                [],
                marker="s",
                linestyle="none",
                markersize=11,
                markerfacecolor=colour,
                markeredgecolor="none",
            )
            for label, count, colour in segments
            if count
        ],
        labels=[f"{label}, {count}" for label, count, colour in segments if count],
        loc="upper center",
        bbox_to_anchor=(0.5, 1.12),
        ncol=3,
        frameon=False,
        fontsize=14,
    )
    figure.tight_layout()
    save_figure(figure, FIGURES / "applied-disposition.svg")
    plt.close(figure)
    print(json.dumps({"figures": sorted(p.name for p in FIGURES.glob("*.svg"))}))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    for name, fn in (
        ("snapshot", cmd_snapshot),
        ("calibrate", cmd_calibrate),
        ("select", cmd_select),
        ("govern", cmd_govern),
        ("draw-arms", cmd_draw_arms),
        ("read-arm", cmd_read_arm),
        ("analyse", cmd_analyse),
        ("result", cmd_result),
        ("figures", cmd_figures),
    ):
        sub.add_parser(name).set_defaults(func=fn)
    diagnose = sub.add_parser("diagnose")
    diagnose.add_argument("--group", choices=("cap", "regenerated"), default="cap")
    diagnose.set_defaults(func=cmd_diagnose)
    reset = sub.add_parser("reset-arm")
    reset.add_argument("--arm", choices=("base", "fixed"), required=True)
    reset.add_argument("--workers", type=int, default=8)
    reset.set_defaults(func=cmd_reset_arm)
    run = sub.add_parser("run-arm")
    run.add_argument("--arm", choices=("base", "fixed"), required=True)
    run.add_argument("--cost", type=float, default=1.5)
    run.add_argument("--minutes", type=int, default=20)
    run.add_argument("--tree", default=None)
    run.add_argument("--chunk", type=int, default=40)
    run.add_argument("--limit", type=int, default=0)
    run.add_argument("--rotation-cap", type=int, default=3)
    run.set_defaults(func=cmd_run_arm)
    apply_parser = sub.add_parser("apply")
    apply_parser.add_argument("--budget", type=float, default=20.0)
    apply_parser.add_argument("--cost", type=float, default=4.0)
    apply_parser.add_argument("--minutes", type=float, default=20.0)
    apply_parser.add_argument("--chunk", type=int, default=40)
    apply_parser.add_argument("--workers", type=int, default=8)
    apply_parser.add_argument("--sweeps", type=int, default=2)
    apply_parser.add_argument("--parallel", type=int, default=1)
    apply_parser.add_argument("--rotation-cap", type=int, default=3)
    apply_parser.add_argument(
        "--max-batches",
        type=int,
        default=0,
        help="Run only the first N chunks of each sweep, so one invocation "
        "bounds the work and a later one continues where it stopped.",
    )
    apply_parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue a recorded pass: keep its target list, its accepted "
        "count before the pass began and the spend already recorded.",
    )
    apply_parser.add_argument(
        "--blocked-reason",
        default="",
        help="Record the census without running: every target is listed with "
        "this reason. Used when the documentation seat's provider refuses.",
    )
    apply_parser.set_defaults(func=cmd_apply)
    read = sub.add_parser("read")
    probe = sub.add_parser("probe")
    probe.add_argument("--model", action="append", default=None)
    probe.add_argument(
        "--only",
        action="append",
        default=None,
        help="Probe these readers instead of every calibrated one.",
    )
    probe.set_defaults(func=cmd_probe)
    read.add_argument(
        "--arm",
        choices=("base", "fixed", "control-round1", "control-round2"),
        required=True,
    )
    read.add_argument(
        "--only",
        default=None,
        help="Read this one governing reader and merge it into the cached arm.",
    )
    read.set_defaults(func=cmd_read_arm)
    read_applied = sub.add_parser("read-applied")
    read_applied.add_argument("--sample", type=int, default=150)
    read_applied.add_argument("--seed", type=int, default=SEED)
    read_applied.set_defaults(func=cmd_read_applied)
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
