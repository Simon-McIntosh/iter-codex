"""Measure and adopt the per-rule reader that names a refusal's broken rule.

The whole-rule reader refuses a name with one probability and no rule. This
script measures the per-rule attribution that supplies the rule: it fixes the
attribution threshold on the labelled development names, draws a flagged
population by seed, reads it per rule, hands it blind to an independent
reader, refines each name in two forms (named rules and the bare veto), and
scores both forms' outputs blind.

Every artifact lands beside this script. Spend is accumulated across the steps
and capped.

Usage:
    python decision-reading-lifts-sn-quality-s18.py calibrate
    python decision-reading-lifts-sn-quality-s18.py draw
    python decision-reading-lifts-sn-quality-s18.py attribute
    python decision-reading-lifts-sn-quality-s18.py refine
    python decision-reading-lifts-sn-quality-s18.py pool
    python decision-reading-lifts-sn-quality-s18.py score
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import random
import sys
from collections.abc import Sequence
from pathlib import Path

FRAGMENTS = Path(__file__).resolve().parent
SNAPSHOT = Path("/home/ITER/mcintos/.cache/imas-codex-name-reading/live-names.jsonl")
HOLDOUT = FRAGMENTS / "final-holdout"

CALIBRATION = FRAGMENTS / "decision-reading-lifts-sn-quality-s18-calibration.json"
DRAW = FRAGMENTS / "decision-reading-lifts-sn-quality-s18-draw.json"
ATTRIBUTION = FRAGMENTS / "decision-reading-lifts-sn-quality-s18-attribution.json"
AGREEMENT_PACKET = (
    FRAGMENTS / "decision-reading-lifts-sn-quality-s18-agreement-packet.json"
)
AGREEMENT_READING = (
    FRAGMENTS / "decision-reading-lifts-sn-quality-s18-agreement-reading.json"
)
REFINE_OUTPUTS = FRAGMENTS / "decision-reading-lifts-sn-quality-s18-refine.json"
CONTROLS = FRAGMENTS / "decision-reading-lifts-sn-quality-s18-controls.json"
REPAIR_PACKET = FRAGMENTS / "decision-reading-lifts-sn-quality-s18-repair-packet.json"
REPAIR_READING = FRAGMENTS / "decision-reading-lifts-sn-quality-s18-repair-reading.json"
RESULT = FRAGMENTS / "decision-reading-lifts-sn-quality-s18-per-rule-reading.json"
BASE_S2 = FRAGMENTS / "decision-reading-lifts-sn-quality-s2.json"

SPEND_CAP = 15.0
DRAW_SEED = 20261204
DRAW_SIZE = 100
POOL_SEED = 20261205


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def write_json(path: Path, value) -> str:
    text = json.dumps(value, indent=1)
    path.write_text(text + "\n")
    return sha256_text(text + "\n")


def read_json(path: Path):
    return json.loads(path.read_text())


def live_rows() -> dict[str, dict]:
    rows = {}
    for line in SNAPSHOT.read_text().splitlines():
        row = json.loads(line)
        rows[row["sn_id"]] = row
    return rows


def rules_version() -> str:
    from iter_codex.standard_names.name_reading import rules_version as version

    return version()


def spend_total() -> float:
    total = 0.0
    for path in (CALIBRATION, ATTRIBUTION, REFINE_OUTPUTS, CONTROLS):
        if path.exists():
            total += float(read_json(path).get("spend_usd") or 0.0)
    return total


def guard_spend(added: float = 0.0) -> None:
    if spend_total() + added > SPEND_CAP:
        raise SystemExit(
            f"refusing to spend: {spend_total() + added:.2f} USD exceeds the "
            f"{SPEND_CAP} USD cap"
        )


# ----------------------------------------------------------------------
# Threshold calibration on the labelled development names.
# ----------------------------------------------------------------------


def whole_rule_flag_rate() -> dict:
    """The whole-rule reader's flag rate on names labelled conforming."""
    from iter_codex.standard_names.name_reading import ADOPTED_MODEL, ADOPTED_THRESHOLD

    score = read_json(HOLDOUT / "final-holdout-score.json")
    arm = score["arms"].get(ADOPTED_MODEL)
    if arm is None:
        raise SystemExit(f"no {ADOPTED_MODEL} arm in the holdout score")
    probabilities = arm["probabilities"]
    labels = {
        row["name"]: row["label"]
        for row in read_json(HOLDOUT / "reference-labels.json")["labels"]
    }
    conforming = [row for row in probabilities if labels.get(row["name"]) == "conforms"]
    flagged = [row for row in conforming if row["probability"] >= ADOPTED_THRESHOLD]
    return {
        "threshold": ADOPTED_THRESHOLD,
        "conforming_names": len(conforming),
        "flagged_conforming": len(flagged),
        "conforming_flag_rate": len(flagged) / max(len(conforming), 1),
    }


def per_rule_flags(row: dict, threshold: float) -> bool:
    """Whether any rule's probability reaches the attribution threshold."""
    return any(
        probability >= threshold for probability in row["probabilities"].values()
    )


def _threshold_from(calibration: dict) -> dict:
    comparison = whole_rule_flag_rate()
    target = comparison["conforming_flag_rate"]
    names = calibration["names"]
    labels = calibration["labels"]
    labelled_break = [
        row for row in names if labels.get(row["name"]) == "breaks_a_rule"
    ]
    labelled_conform = [row for row in names if labels.get(row["name"]) == "conforms"]

    def at(step: int) -> dict:
        threshold = step / 20
        conform_flagged = sum(
            1 for row in labelled_conform if per_rule_flags(row, threshold)
        )
        break_named = sum(1 for row in labelled_break if per_rule_flags(row, threshold))
        return {
            "threshold": round(threshold, 4),
            "conforming_flag_rate": conform_flagged / max(len(labelled_conform), 1),
            "break_attribution_rate": break_named / max(len(labelled_break), 1),
        }

    curve = [at(step) for step in range(1, 20)]
    feasible = [
        point for point in curve if point["conforming_flag_rate"] <= target + 1e-12
    ]
    chosen = max(
        feasible or curve,
        key=lambda point: (point["break_attribution_rate"], -point["threshold"]),
    )
    return {
        "whole_rule": comparison,
        "curve": curve,
        "chosen": chosen,
        "rule": (
            "the per-rule threshold whose name-level flag rate on labelled "
            "conforming names does not exceed the whole-rule reader's, "
            "maximising the break attribution rate among those"
        ),
    }


def calibrate() -> int:
    from iter_codex.standard_names.name_rule_attribution import (
        read_rule_probabilities,
    )

    packet = read_json(HOLDOUT / "holdout-packet.json")
    labels = {
        row["name"]: row["label"]
        for row in read_json(HOLDOUT / "reference-labels.json")["labels"]
    }
    names = []
    spend = 0.0
    for index, row in enumerate(packet):
        sources = row.get("source_descriptions") or []
        if isinstance(sources, str):
            sources = json.loads(sources)
        record = {
            "sn_id": row["name"],
            "unit": row.get("unit"),
            "definition": row.get("definition") or "",
            "documentation": row.get("documentation") or "",
            "source_descriptions": sources,
        }
        attribution = read_rule_probabilities(record, omit_examples=[row["name"]])
        spend += attribution.cost_usd
        guard_spend(spend)
        names.append(
            {
                "name": row["name"],
                "probabilities": dict(attribution.probabilities),
                "cost_usd": attribution.cost_usd,
            }
        )
        print(f"calibrate {index + 1}/{len(packet)} spend={spend:.4f}", flush=True)
    calibration = {
        "node": "decision-reading-lifts-sn-quality-s18",
        "design": "per-rule probabilities on the whole labelled development set",
        "rules_version": rules_version(),
        "labels": labels,
        "names": names,
        "spend_usd": spend,
    }
    write_json(CALIBRATION, calibration)
    calibration["threshold_choice"] = _threshold_from(calibration)
    calibration["document_sha256"] = write_json(CALIBRATION, calibration)
    print(json.dumps(calibration["threshold_choice"]["chosen"], indent=1))
    return 0


# ----------------------------------------------------------------------
# The seeded draw over the population the earlier measurement flagged.
# ----------------------------------------------------------------------


def draw() -> int:
    s2 = read_json(BASE_S2)
    breaks = s2["breaks"]
    flagged = [record["name"] for record in breaks]
    domains = {record["name"]: record["domain"] for record in breaks}
    refusal = {record["name"]: record["probability"] for record in breaks}
    ordered = sorted(flagged, key=lambda name: sha256_text(f"{DRAW_SEED}:{name}"))
    chosen = ordered[:DRAW_SIZE]
    rows = live_rows()
    missing = [name for name in chosen if name not in rows]
    if missing:
        raise SystemExit(f"names missing from the live-name snapshot: {missing[:5]}")
    document = {
        "node": "decision-reading-lifts-sn-quality-s18",
        "seed": DRAW_SEED,
        "size": DRAW_SIZE,
        "population": {
            "source": BASE_S2.name,
            "flagged": len(flagged),
            "names_sha256": sha256_text("\n".join(sorted(flagged))),
        },
        "order_rule": "sha256('<seed>:<name>') ascending",
        "names": chosen,
        "rows": [
            {
                "name": name,
                "domain": domains[name],
                "refusal_probability": refusal[name],
                "unit": rows[name].get("unit"),
                "definition": rows[name].get("description") or "",
                "documentation": rows[name].get("documentation") or "",
                "source_descriptions": rows[name].get("source_descriptions") or [],
            }
            for name in chosen
        ],
        "spend_usd": 0.0,
    }
    document["document_sha256"] = write_json(DRAW, document)
    print(f"drew {len(chosen)} of {len(flagged)} names")
    return 0


# ----------------------------------------------------------------------
# Per-rule attribution of the drawn names and the blind agreement packet.
# ----------------------------------------------------------------------


def attribute() -> int:
    from iter_codex.standard_names.name_rule_attribution import (
        RULE_BREAK_THRESHOLD,
        read_rule_probabilities,
        rendered_rules,
    )

    drawn = read_json(DRAW)
    rows = live_rows()
    records = []
    spend = 0.0
    for index, name in enumerate(drawn["names"]):
        attribution = read_rule_probabilities(rows[name], omit_examples=[name])
        spend += attribution.cost_usd
        guard_spend(spend)
        named = [
            {"rule": rule, "probability": probability}
            for rule, probability in attribution.probabilities.items()
            if probability >= RULE_BREAK_THRESHOLD
        ]
        named.sort(key=lambda item: -item["probability"])
        records.append(
            {
                "name": name,
                "rules_version": attribution.rules_version,
                "probabilities": dict(attribution.probabilities),
                "named_rules": named,
            }
        )
        print(
            f"attribute {index + 1}/{len(drawn['names'])} spend={spend:.4f}",
            flush=True,
        )
    document = {
        "node": "decision-reading-lifts-sn-quality-s18",
        "rules_version": rules_version(),
        "threshold": RULE_BREAK_THRESHOLD,
        "threshold_choice": read_json(CALIBRATION).get("threshold_choice"),
        "names": records,
        "spend_usd": spend,
    }
    document["document_sha256"] = write_json(ATTRIBUTION, document)
    rules = rendered_rules()
    packet = {
        "instructions": (
            "For each name below, read it against the naming rules of the live "
            "rules version carried in this packet. Return the id of every rule "
            "the name breaks, or an empty list when it breaks none. Judge each "
            "name on its own and do not consult any other reading."
        ),
        "rules_version": rules_version(),
        "rules": [{"id": rule, "text": body["text"]} for rule, body in rules.items()],
        "names": [
            {
                "index": index,
                "name": name,
                "unit": rows[name].get("unit"),
                "definition": rows[name].get("description") or "",
                "documentation": rows[name].get("documentation") or "",
                "source_descriptions": rows[name].get("source_descriptions") or [],
            }
            for index, name in enumerate(drawn["names"])
        ],
    }
    packet["document_sha256"] = write_json(AGREEMENT_PACKET, packet)
    print(f"attributed {len(records)} names; agreement packet written")
    return 0


# ----------------------------------------------------------------------
# Refine each drawn name in two forms, without graph writes.
# ----------------------------------------------------------------------


def refine() -> int:
    from iter_codex.discovery.base.llm import acall_llm_structured
    from iter_codex.llm.prompt_loader import load_prompt_config, render_prompt
    from iter_codex.settings import get_model, get_reasoning_effort
    from iter_codex.standard_names.context import build_compose_context
    from iter_codex.standard_names.models import RefinedName
    from iter_codex.standard_names.name_reading import ADOPTED_THRESHOLD
    from iter_codex.standard_names.name_rule_attribution import (
        RuleAttribution,
        refusal_documents,
    )
    from iter_codex.standard_names.review.cascade import (
        READER_REFUSAL_CHECK,
        CascadeRoute,
        _failed_check_instructions,
    )

    drawn = read_json(DRAW)
    attribution_doc = read_json(ATTRIBUTION)
    attribution = {row["name"]: row for row in attribution_doc["names"]}
    threshold = float(attribution_doc["threshold"])
    base = build_compose_context()
    config = load_prompt_config("sn_composition_rules")
    model = get_model("sn-refine")
    effort = get_reasoning_effort("sn-refine")
    version = rules_version()
    if not model:
        raise SystemExit("no model is configured for the sn-refine seat")

    def messages(row: dict, form: str) -> list[dict[str, str]]:
        item = {
            "id": row["name"],
            "name": row["name"],
            "path": "",
            "dd_units": row.get("unit"),
            "unit": row.get("unit"),
            "dd_description": row.get("definition") or "",
            "dd_documentation": row.get("documentation") or "",
            "description": row.get("definition") or "",
            "physics_domain": row.get("domain") or "",
        }
        probability = float(row["refusal_probability"])
        details = {
            READER_REFUSAL_CHECK: {
                "probability": probability,
                "cutoff": ADOPTED_THRESHOLD,
                "criterion": (
                    "Does the name break a naming rule as the whole-rule reader "
                    "reads the rules?"
                ),
                "evidence": (
                    f"break probability {probability:.4f} at the reader's "
                    f"fixed threshold {ADOPTED_THRESHOLD:.4f}"
                ),
                "rules_version": version,
            }
        }
        failed = {READER_REFUSAL_CHECK}
        if form == "named":
            read = RuleAttribution(
                rules_version=version,
                probabilities=attribution[row["name"]]["probabilities"],
                cost_usd=0.0,
            )
            for document in refusal_documents(read, threshold):
                failed.add(document["id"])
                details[document["id"]] = {
                    "probability": document["probability"],
                    "cutoff": document["cutoff"],
                    "criterion": document["criterion"],
                    "evidence": document["evidence"],
                    "rules_version": document["rules_version"],
                }
        route = CascadeRoute(
            route="refine",
            probability=probability,
            failed_checks=tuple(sorted(failed)),
            check_details=details,
        )
        checks = _failed_check_instructions(route, item, "name")
        item["reviewer_comments_per_dim_name"] = json.dumps({"failed_checks": checks})
        context = {
            **base,
            "item": item,
            "chain_history": [],
            "chain_length": 1,
            "hybrid_neighbours": [],
            "fanout_evidence": "",
            "compose_scored_examples": [],
            "composition_rules": config.get("composition_rules") or [],
            "composition_rules_version": str(config.get("version") or ""),
            "failed_checks": checks,
        }
        return [
            {
                "role": "system",
                "content": render_prompt("sn/refine_name_system", context),
            },
            {"role": "user", "content": render_prompt("sn/refine_name_user", context)},
        ]

    state = (
        read_json(REFINE_OUTPUTS)
        if REFINE_OUTPUTS.exists()
        else {
            "node": "decision-reading-lifts-sn-quality-s18",
            "model": model,
            "rules_version": version,
            "attribute_threshold": threshold,
            "names": {},
            "spend_usd": 0.0,
        }
    )
    records = state["names"]
    semaphore = asyncio.Semaphore(8)
    lock = asyncio.Lock()
    completed = 0

    async def one(row: dict, form: str) -> None:
        nonlocal completed
        done = records.get(row["name"], {}).get("arms", {}).get(form) or {}
        if done.get("candidate") or done.get("error"):
            return
        context = messages(row, form)
        async with semaphore:
            try:
                result = await acall_llm_structured(
                    model=model,
                    messages=context,
                    response_model=RefinedName,
                    service="standard-names",
                    reasoning_effort=effort,
                )
                parsed, cost, _tokens = result
                candidate = parsed.name
                error = None
            except Exception as exc:
                parsed, cost, candidate, error = None, 0.0, None, repr(exc)
        async with lock:
            record = records.setdefault(
                row["name"],
                {
                    "name": row["name"],
                    "domain": row.get("domain"),
                    "unit": row.get("unit"),
                    "definition": row.get("definition"),
                    "refusal_probability": float(row["refusal_probability"]),
                    "arms": {},
                },
            )
            record["arms"][form] = {
                "candidate": candidate,
                "description": getattr(parsed, "description", None),
                "reason": getattr(parsed, "reason", None),
                "cost_usd": float(cost or 0.0),
                "error": error,
            }
            state["spend_usd"] = float(state.get("spend_usd") or 0.0) + float(
                cost or 0.0
            )
        guard_spend(0.0)
        async with lock:
            completed += 1
            if completed % 20 == 0:
                state["document_sha256"] = write_json(REFINE_OUTPUTS, state)
                print(
                    f"refine {completed} calls spend={state['spend_usd']:.4f}",
                    flush=True,
                )

    async def run() -> None:
        await asyncio.gather(
            *(one(row, form) for row in drawn["rows"] for form in ("named", "bare"))
        )

    asyncio.run(run())
    state["document_sha256"] = write_json(REFINE_OUTPUTS, state)
    print(f"refine complete: {len(records)} names, spend={state['spend_usd']:.4f}")
    return 0


# ----------------------------------------------------------------------
# Pool the two forms' outputs into one blind packet.
# ----------------------------------------------------------------------


def pool() -> int:
    from iter_codex.standard_names.name_rule_attribution import rendered_rules

    state = read_json(REFINE_OUTPUTS)
    candidates: dict[str, dict] = {}
    for record in state["names"].values():
        for form in ("named", "bare"):
            arm = record["arms"].get(form) or {}
            candidate = arm.get("candidate")
            if not candidate:
                continue
            entry = candidates.setdefault(
                candidate,
                {
                    "name": candidate,
                    "definition": record.get("definition") or "",
                    "unit": record.get("unit"),
                    "sources": [],
                },
            )
            entry["sources"].append({"name": record["name"], "form": form})
    ordered = list(candidates.values())
    random.Random(POOL_SEED).shuffle(ordered)
    for index, entry in enumerate(ordered):
        entry["candidate_id"] = f"c{index:03d}"
    rules = rendered_rules()
    packet = {
        "instructions": (
            "Each candidate below is a standard name proposed for the quantity "
            "its definition states. Read each candidate against the naming "
            "rules of the live rules version, blind to which prompt produced "
            "it. Return the id of every rule it breaks, or an empty list when "
            "it breaks none."
        ),
        "rules_version": rules_version(),
        "rules": [{"id": rule, "text": body["text"]} for rule, body in rules.items()],
        "candidates": ordered,
    }
    packet["document_sha256"] = write_json(REPAIR_PACKET, packet)
    print(
        f"pooled {len(ordered)} unique candidates from "
        f"{sum(len(state['names'][n]['arms']) for n in state['names'])} outputs"
    )
    return 0


# ----------------------------------------------------------------------
# Score the two forms' blind reading.
# ----------------------------------------------------------------------


def score() -> int:
    from iter_codex.standard_names.benchmark import wilson_interval

    state = read_json(REFINE_OUTPUTS)
    packet = read_json(REPAIR_PACKET)
    reading = read_json(REPAIR_READING)
    verdicts = reading.get("verdicts") or {}
    flags = {}
    for entry in packet["candidates"]:
        verdict = verdicts.get(entry["candidate_id"]) or {}
        rules = verdict.get("rules")
        flags[entry["candidate_id"]] = bool(rules)
    source_for = {}
    for entry in packet["candidates"]:
        for source in entry["sources"]:
            source_for[(source["name"], source["form"])] = entry["candidate_id"]

    per_form = {"named": [], "bare": []}
    paired = []
    for record in state["names"].values():
        pair = {}
        for form in ("named", "bare"):
            candidate_id = source_for.get((record["name"], form))
            if candidate_id is None:
                continue
            pair[form] = flags[candidate_id]
            per_form[form].append(flags[candidate_id])
        if len(pair) == 2:
            paired.append(pair)

    summary = {}
    for form, values in per_form.items():
        breaks = sum(1 for value in values if value)
        low, high = wilson_interval(breaks, len(values))
        summary[form] = {
            "names": len(values),
            "breaks": breaks,
            "break_rate": (breaks / len(values)) if values else None,
            "wilson_low": low,
            "wilson_high": high,
        }

    differences = [int(row["bare"]) - int(row["named"]) for row in paired]
    n = len(differences)
    point = (sum(differences) / n) if n else None
    if n:
        rng = random.Random(POOL_SEED)
        draws = sorted(
            sum(differences[rng.randrange(n)] for _ in range(n)) / n
            for _ in range(10000)
        )
        interval = (draws[int(0.025 * len(draws))], draws[int(0.975 * len(draws)) - 1])
    else:
        interval = (None, None)
    adopted = bool(interval[0] is not None and interval[0] > 0)
    result = {
        "node": "decision-reading-lifts-sn-quality-s18",
        "rules_version": rules_version(),
        "forms": summary,
        "paired": {
            "names": n,
            "difference": "bare break rate minus named break rate",
            "point": point,
            "interval_low": interval[0],
            "interval_high": interval[1],
            "resamples": 10000,
            "seed": POOL_SEED,
        },
        "adopted": adopted,
        "read_names": len(verdicts),
        "document_sha256": None,
    }
    result["document_sha256"] = write_json(
        FRAGMENTS / "decision-reading-lifts-sn-quality-s18-repair-score.json", result
    )
    print(json.dumps(result, indent=1))
    return 0


# ----------------------------------------------------------------------
# Agreement with the independent reading.
# ----------------------------------------------------------------------


def agree() -> int:
    from iter_codex.standard_names.benchmark import wilson_interval

    attribution = read_json(ATTRIBUTION)
    reading = read_json(AGREEMENT_READING)
    verdicts = reading.get("verdicts") or {}
    rows = []
    for record in attribution["names"]:
        verdict = verdicts.get(record["name"])
        if not isinstance(verdict, dict):
            continue
        reader_rules = {str(rule) for rule in verdict.get("rules") or []}
        named = {item["rule"] for item in record["named_rules"]}
        rows.append(
            {
                "name": record["name"],
                "attributed": sorted(named),
                "reader": sorted(reader_rules),
                "shared": sorted(named & reader_rules),
                "shared_rule": bool(named & reader_rules),
                "exact_set": named == reader_rules,
                "both_none": not named and not reader_rules,
                "reader_none": not reader_rules,
            }
        )
    shared = sum(1 for row in rows if row["shared_rule"])
    exact = sum(1 for row in rows if row["exact_set"])
    both_none = sum(1 for row in rows if row["both_none"])
    low, high = wilson_interval(shared, len(rows))
    result = {
        "node": "decision-reading-lifts-sn-quality-s18",
        "rules_version": attribution["rules_version"],
        "reader": reading.get("reader") or "independent reader",
        "names_drawn": len(attribution["names"]),
        "names_read": len(rows),
        "shared_rule_count": shared,
        "shared_rule_rate": (shared / len(rows)) if rows else None,
        "wilson_low": low,
        "wilson_high": high,
        "exact_set_count": exact,
        "both_none_count": both_none,
        "reader_named_none": sum(1 for row in rows if row["reader_none"]),
        "rows": rows,
        "document_sha256": None,
    }
    result["document_sha256"] = write_json(
        FRAGMENTS / "decision-reading-lifts-sn-quality-s18-agreement.json", result
    )
    print(
        json.dumps(
            {key: value for key, value in result.items() if key != "rows"}, indent=1
        )
    )
    return 0


# ----------------------------------------------------------------------
# The record: every measurement above, and the adoption decision.
# ----------------------------------------------------------------------


def report() -> int:
    calibration = read_json(CALIBRATION)
    draw_doc = read_json(DRAW)
    attribution = read_json(ATTRIBUTION)
    agreement_path = FRAGMENTS / "decision-reading-lifts-sn-quality-s18-agreement.json"
    repair_path = FRAGMENTS / "decision-reading-lifts-sn-quality-s18-repair-score.json"
    agreement = read_json(agreement_path) if agreement_path.exists() else None
    repair = read_json(repair_path) if repair_path.exists() else None
    controls = read_json(CONTROLS) if CONTROLS.exists() else None
    adoption = {
        "adopted": bool(repair and repair["adopted"]),
        "basis": (
            "the paired difference of the two forms' break rates lies wholly in "
            "the named form's favour"
        ),
        "setting": "sn-review.name-refine-failing-rules",
        "default": "bare",
    }
    document = {
        "node": "decision-reading-lifts-sn-quality-s18",
        "rules_version": attribution["rules_version"],
        "threshold": attribution["threshold"],
        "threshold_choice": calibration.get("threshold_choice"),
        "draw": {
            "seed": draw_doc["seed"],
            "size": draw_doc["size"],
            "population": draw_doc["population"],
            "names": draw_doc["names"],
        },
        "attribution": [
            {
                "name": record["name"],
                "named_rules": record["named_rules"],
            }
            for record in attribution["names"]
        ],
        "agreement": agreement,
        "repair": repair,
        "controls": controls,
        "adoption": adoption,
        "spend_usd": spend_total(),
        "document_sha256": None,
    }
    document["document_sha256"] = write_json(RESULT, document)
    print(
        f"wrote {RESULT.name}: shared-rule agreement "
        f"{agreement['shared_rule_count'] if agreement else 'missing'}, "
        f"repair adopted={adoption['adopted']}, spend={document['spend_usd']:.4f}"
    )
    return 0


def main(argv: Sequence[str]) -> int:
    commands = {
        "calibrate": calibrate,
        "draw": draw,
        "attribute": attribute,
        "refine": refine,
        "pool": pool,
        "score": score,
        "agree": agree,
        "controls": controls,
        "report": report,
    }
    if not argv or argv[0] not in commands:
        print(__doc__)
        return 2
    return commands[argv[0]]()


# ----------------------------------------------------------------------
# Negative controls.
# ----------------------------------------------------------------------


CONFORMING_CONTROL_NAMES = 5


def controls() -> int:
    from iter_codex.standard_names.name_reading import (
        ADOPTED_THRESHOLD,
        ask_adopted,
    )
    from iter_codex.standard_names.name_rule_attribution import (
        RULE_BREAK_THRESHOLD,
        read_rule_probabilities,
    )

    labels = {
        row["name"]: row["label"]
        for row in read_json(HOLDOUT / "reference-labels.json")["labels"]
    }
    score = read_json(HOLDOUT / "final-holdout-score.json")
    from iter_codex.standard_names.name_reading import ADOPTED_MODEL

    probabilities = {
        row["name"]: row["probability"]
        for row in score["arms"][ADOPTED_MODEL]["probabilities"]
    }
    rows = live_rows()
    conforming = [
        name
        for name, label in labels.items()
        if label == "conforms" and name in probabilities and name in rows
    ]
    conforming.sort(key=lambda name: probabilities[name])
    chosen = conforming[:CONFORMING_CONTROL_NAMES]
    spend = 0.0

    def record(name: str) -> dict:
        row = rows[name]
        return {
            "sn_id": name,
            "unit": row.get("unit"),
            "definition": row.get("description") or "",
            "documentation": row.get("documentation") or "",
            "source_descriptions": row.get("source_descriptions") or [],
        }

    clear = []
    for name in chosen:
        attribution = read_rule_probabilities(record(name))
        spend += attribution.cost_usd
        clear.append(
            {
                "name": name,
                "whole_rule_probability": probabilities[name],
                "named_rules": [
                    rule
                    for rule, probability in attribution.probabilities.items()
                    if probability >= RULE_BREAK_THRESHOLD
                ],
                "maximum_probability": max(attribution.probabilities.values()),
            }
        )

    plants = []
    for name, rule, suffix in (
        (chosen[0], "NC-7", "_2d"),
        (chosen[1], "NC-31", "_profile"),
    ):
        planted = name + suffix
        row = record(name)
        row["sn_id"] = planted
        probability, reader_cost = ask_adopted(row)
        spend += reader_cost
        attribution = read_rule_probabilities(row)
        spend += attribution.cost_usd
        named = [
            rule_id
            for rule_id, value in attribution.probabilities.items()
            if value >= RULE_BREAK_THRESHOLD
        ]
        target = attribution.probabilities.get(rule, 0.0)
        top_rule, top_probability = max(
            attribution.probabilities.items(), key=lambda item: item[1]
        )
        plants.append(
            {
                "base_name": name,
                "planted_name": planted,
                "stated_rule": rule,
                "whole_rule_probability": probability,
                "whole_rule_refused": (
                    probability is not None and probability >= ADOPTED_THRESHOLD
                ),
                "named_rules": named,
                "stated_rule_probability": target,
                "highest_rule": top_rule,
                "highest_probability": top_probability,
                "stated_rule_is_highest": top_rule == rule,
            }
        )
    guard_spend(spend)
    document = {
        "node": "decision-reading-lifts-sn-quality-s18",
        "rules_version": rules_version(),
        "threshold": RULE_BREAK_THRESHOLD,
        "whole_rule_threshold": ADOPTED_THRESHOLD,
        "conforming": clear,
        "planted": plants,
        "spend_usd": spend,
    }
    write_json(CONTROLS, document)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
