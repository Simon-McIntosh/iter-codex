"""Carry every live name's documentation to accepted, or a terminal reason.

A live name is one whose ``name_stage`` is not ``superseded``. The population
under repair is every live name whose ``docs_stage`` is not ``accepted``. Two
independent description readers are calibrated on a planted set (including
definitions narrower than their bound sources) before any share is reported,
then read the capped documents and a seeded sample of accepted documents
blind. A seeded half of each reader's own flags is held out of repair, the rest
of the population is carried through the pipeline, and both readers read the
same names again. The measure is the repaired group's change in defect share
minus the held-out group's, per reader.

Subcommands::

    census     write the live-name census and a fresh snapshot
    calibrate  calibrate candidate readers on the planted set
    first      read the capped documents and the accepted sample, blind
    plan       fix the holdout and the repair list
    second     read the repaired, held-out and unrepaired names, blind
    result     assemble the compact record, figure and fragment
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import random
import re
from pathlib import Path
from typing import Any

FRAGMENTS = Path(__file__).resolve().parent
ROOT = FRAGMENTS.parents[3]
RUN = Path(
    "/home/ITER/mcintos/.config/reckon/crew/runs/"
    "r-20261207T105809413345-decision-reading-lifts-sn-quality-s28/docs-repair-pass"
)
RUN.mkdir(parents=True, exist_ok=True)

SNAPSHOT = RUN / "snapshot.jsonl"
CENSUS = RUN / "census.json"
CALIBRATION = RUN / "calibration.json"
FIRST = RUN / "first-reading.json"
PLAN = RUN / "plan.json"
SECOND = RUN / "second-reading.json"
RECORD = FRAGMENTS / "docs-repair-pass.json"

SAMPLE_SEED = 20261218
SAMPLE_SIZE = 300
PLANT_COUNT = 36
PLANT_DETECTION_FLOOR = 0.80
NATURAL_FRACTION_CEILING = 0.20
NATURAL_BUDGET_FOR_THRESHOLD = 0.10
HOLDOUT_SEED = SAMPLE_SEED + 11
HOLDOUT_MIN = 30
RULES_REL = "iter_codex/llm/config/sn_composition_rules.yaml"
SERVICE = "standard-names"
CONCURRENCY = 16


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def write_json(path: Path, value: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, indent=1, ensure_ascii=False) + "\n"
    path.write_text(text, encoding="utf-8")
    return sha256_text(text)


def wilson(successes: int, total: int) -> dict[str, Any]:
    if total == 0:
        return {"point": None, "low": None, "high": None, "successes": 0, "total": 0}
    z = 1.959963984540054
    p = successes / total
    denom = 1.0 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return {
        "point": p,
        "low": max(0.0, centre - half),
        "high": min(1.0, centre + half),
        "successes": successes,
        "total": total,
    }


def bootstrap_diff(
    pairs: list[tuple[float, float]], seed: int = SAMPLE_SEED + 21
) -> dict[str, Any]:
    """95% interval on the mean of paired differences."""
    if not pairs:
        return {"point": None, "low": None, "high": None, "n": 0}
    rng = random.Random(seed)
    diffs = [a - b for a, b in pairs]
    n = len(diffs)
    means = []
    for _ in range(4000):
        means.append(sum(rng.choice(diffs) for _ in range(n)) / n)
    means.sort()
    return {
        "point": sum(diffs) / n,
        "low": means[int(0.025 * len(means))],
        "high": means[int(0.975 * len(means))],
        "n": n,
        "seed": seed,
    }


def rules_version() -> str:
    import yaml

    return str(yaml.safe_load((ROOT / RULES_REL).read_text()).get("version") or "unknown")


# ---------------------------------------------------------------- protocol


def _description_module():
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
    """The acceptance question the reliability gate calibrates.

    The protocol's question names a contradiction with a binding source; a
    definition narrowed to a subset of what those sources cover is a separate
    defect this section's planted set requires readers to catch, so it is
    stated in the question rather than left implied. The same text is used in
    the calibration and in both readings.
    """
    return _description_module().reader_question_text() + NARROWING_CLAUSE


def description_question() -> dict[str, Any]:
    return {"verdict": {"type": "noul", "instructions": reader_instruction()}}


def document_text(row: dict[str, Any]) -> dict[str, Any]:
    return _description_module().document_text(row)


def graph():
    from iter_codex.graph.client import GraphClient

    return GraphClient()


def live_rows() -> list[dict[str, Any]]:
    """Every live name with its documentation state and binding sources.

    Live is ``name_stage <> 'superseded'``, the definition the section's census
    reconciles to its total. The rules reader's own live set drops the
    ``exhausted`` name stage, so its query is run with the full live set here.
    """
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
                   sn.physics_domain AS physics_domain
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
                "source_descriptions": list(row.get("source_descriptions") or ()),
            }
        )
    rows.sort(key=lambda r: str(r["sn_id"]))
    return rows


def snapshot_rows() -> list[dict]:
    return [json.loads(line) for line in SNAPSHOT.read_text().splitlines()]


def cmd_census(_args) -> int:
    import datetime

    rows = live_rows()
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    SNAPSHOT.write_text(text, encoding="utf-8")
    by_stage: dict[str, int] = {}
    for row in rows:
        key = row.get("docs_stage") or "<null>"
        by_stage[key] = by_stage.get(key, 0) + 1
    accepted = sum(1 for r in rows if r.get("docs_stage") == "accepted")
    census = {
        "node": "decision-reading-lifts-sn-quality-s28",
        "rules_version": rules_version(),
        "live_definition": "name_stage <> 'superseded'",
        "live_total": len(rows),
        "docs_stage_counts": by_stage,
        "accepted": accepted,
        "repair_population": len(rows) - accepted,
        "reconciled": sum(by_stage.values()) == len(rows),
        "snapshot": {"path": str(SNAPSHOT), "sha256": sha256_text(text)},
        "captured_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    write_json(CENSUS, census)
    print(
        json.dumps(
            {
                k: census[k]
                for k in ("live_total", "docs_stage_counts", "repair_population", "reconciled")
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
    """A document whose definition is narrowed past its bound sources."""
    text = str(row.get("documentation") or "").strip()
    paragraphs = re.split(r"\n\s*\n", text)
    claim = rng.choice(NARROWING_CLAIMS)
    planted = "\n\n".join(paragraphs[:1] + [claim] + paragraphs[1:])
    return {
        **row,
        "documentation": planted,
        "planted": {"kind": "narrower", "claim": claim},
    }


def _threshold(probs, kinds, budget=NATURAL_BUDGET_FOR_THRESHOLD):
    naturals = sorted(p for p, k in zip(probs, kinds) if p is not None and k == "natural")
    plants = [p for p, k in zip(probs, kinds) if p is not None and k == "planted"]
    if not naturals or not plants:
        return 1.0, 0.0, 1.0
    for threshold in sorted(set(naturals + plants)):
        natural_rate = sum(1 for p in naturals if p >= threshold) / len(naturals)
        if natural_rate <= budget:
            detection = sum(1 for p in plants if p >= threshold) / len(plants)
            return threshold, detection, natural_rate
    return 1.0, 0.0, 1.0


def _prob(result) -> float | None:
    if result is None:
        return None
    answer = result[0]
    verdict = answer.get("verdict") if answer else None
    if not verdict or verdict.get("type") != "noul":
        return None
    value = verdict.get("noul")
    if not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if 0.0 <= value <= 1.0 else None


async def read_states(model: str, rows: list[dict[str, Any]]) -> tuple[list[float | None], float]:
    from iter_codex.discovery.base.judgment import decide_batch

    states = [document_text(row) for row in rows]
    results, cost = await read_with(model, states)
    return [_prob(result) for result in results], float(cost)


async def read_with(model: str, states: list[dict[str, Any]]):
    from iter_codex.discovery.base.judgment import decide_batch

    questions = description_question()
    results, cost = await decide_batch(
        states,
        questions,
        model=model,
        service=SERVICE,
        concurrency=CONCURRENCY,
        budget_seconds=3600,
    )
    return results, float(cost)


def cmd_calibrate(_args) -> int:
    """Read a planted set and a natural sound set with each candidate reader.

    The natural set is accepted documentation the repair population excludes;
    the planted set inserts a unit contradiction, a narrowing of the definition
    past its binding sources, or a swapped quantity.
    """
    rows = snapshot_rows()
    accepted = [r for r in rows if r.get("docs_stage") == "accepted"]
    rng = random.Random(SAMPLE_SEED)
    sample_names = set(rng.sample(sorted(r["sn_id"] for r in accepted), SAMPLE_SIZE))
    pool = [
        r for r in accepted if r["sn_id"] not in sample_names and r.get("documentation")
    ]
    pool.sort(key=lambda r: r["sn_id"])
    cal_rng = random.Random(SAMPLE_SEED + 2)
    natural = sorted(cal_rng.sample(pool, SAMPLE_SIZE), key=lambda r: r["sn_id"])

    plant_rng = random.Random(SAMPLE_SEED + 3)
    donors = list(natural)
    plant_rng.shuffle(donors)
    plants = []
    for index, row in enumerate(donors[:PLANT_COUNT]):
        kind = ("contradiction", "narrower", "swapped")[index % 3]
        if kind == "contradiction":
            planted = _description_module().plant_contradiction(row)
        elif kind == "narrower":
            planted = plant_narrower(row, plant_rng)
        else:
            donor = donors[(index * 7 + 5) % len(donors)]
            planted = {
                **row,
                "documentation": str(donor.get("documentation") or ""),
                "description": str(donor.get("description") or ""),
                "unit": donor.get("unit"),
                "planted": {"kind": "swapped", "donor": donor["sn_id"]},
            }
        planted["sn_id"] = f"planted-{kind}-{row['sn_id']}"
        plants.append(planted)

    packet = [{"item": r, "kind": "natural", "ref": r["sn_id"]} for r in natural]
    packet += [{"item": r, "kind": "planted", "ref": r["sn_id"]} for r in plants]
    random.Random(SAMPLE_SEED + 4).shuffle(packet)
    states = [document_text(entry["item"]) for entry in packet]
    kinds = [entry["kind"] for entry in packet]

    candidates = [
        "openai/gpt-6-luna-decisions",
        "typesafe/jev-1.14",
        "liquid/d1.3-ultra",
        "google/gemini-decision-1",
        "perplexity/pplx-decider-v1.3:free",
        "microsoft/microsoft-decision-1.1",
    ]
    out: dict[str, Any] = {
        "design": {
            "seed": SAMPLE_SEED + 2,
            "natural": len(natural),
            "planted": len(plants),
            "plant_kinds": sorted({p["planted"]["kind"] for p in plants}),
            "outside_repair_population": True,
            "natural_budget": NATURAL_BUDGET_FOR_THRESHOLD,
            "plant_detection_floor": PLANT_DETECTION_FLOOR,
            "natural_ceiling": NATURAL_FRACTION_CEILING,
            "reader_instruction_sha256": sha256_text(reader_instruction()),
        },
        "packet": {"kinds": kinds},
        "readers": {},
        "spend_usd": 0.0,
    }
    total = 0.0
    for model in candidates:
        results, cost = asyncio.run(read_with(model, states))
        total += cost
        probs = [_prob(result) for result in results]
        threshold, _detection, _natural_rate = _threshold(probs, kinds)
        verdicts = [
            None if p is None else ("defective" if p >= threshold else "conforms")
            for p in probs
        ]
        planted_flags = sum(
            1 for k, v in zip(kinds, verdicts) if k == "planted" and v == "defective"
        )
        natural_flags = sum(
            1 for k, v in zip(kinds, verdicts) if k == "natural" and v == "defective"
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
    out["spend_usd"] = total
    write_json(CALIBRATION, out)
    print(json.dumps({"spend_usd": total}))
    return 0


# ---------------------------------------------------------------- readers


def chosen_readers() -> list[str]:
    """The two reliable readers: highest planted detection, lowest natural rate.

    A reader that failed the gate is never used, and no share is reported
    before this function returns two of them.
    """
    calibration = read_json(CALIBRATION)
    reliable = [
        (model, block)
        for model, block in calibration["readers"].items()
        if block["reliable"]
    ]
    reliable.sort(
        key=lambda item: (
            -item[1]["planted_detection"]["point"],
            item[1]["natural_flag_rate"]["point"],
            item[0],
        )
    )
    chosen = [model for model, _ in reliable[:2]]
    if len(chosen) < 2:
        raise SystemExit(
            "fewer than two description readers reached the reliability gate: "
            + json.dumps({m: b["reliable"] for m, b in calibration["readers"].items()})
        )
    return chosen


def sample_names() -> list[str]:
    accepted = sorted(
        r["sn_id"] for r in snapshot_rows() if r.get("docs_stage") == "accepted"
    )
    return sorted(random.Random(SAMPLE_SEED).sample(accepted, SAMPLE_SIZE))


_SPEND: list[float] = []


def read_group(model: str, rows: list[dict[str, Any]]) -> dict[str, float | None]:
    probs, cost = asyncio.run(read_states(model, rows))
    _SPEND.append(float(cost))
    print(json.dumps({"model": model, "read": len(rows), "spend_usd": cost}), flush=True)
    return {str(row["sn_id"]): p for row, p in zip(rows, probs)}


def cmd_first(_args) -> int:
    rows = {str(r["sn_id"]): r for r in snapshot_rows()}
    capped = [rows[n] for n in sorted(rows) if rows[n].get("docs_stage") == "exhausted"]
    accepted = [rows[n] for n in sample_names()]
    groups = {"capped": capped, "accepted_sample": accepted}
    readers = chosen_readers()
    out: dict[str, Any] = {
        "rules_version": rules_version(),
        "reader_instruction_sha256": sha256_text(reader_instruction()),
        "readers": readers,
        "thresholds": {m: read_json(CALIBRATION)["readers"][m]["threshold"] for m in readers},
        "groups": {name: [str(r["sn_id"]) for r in members] for name, members in groups.items()},
        "readings": {},
        "spend_usd": 0.0,
    }
    total = 0.0
    for model in readers:
        out["readings"][model] = {}
        for name, members in groups.items():
            out["readings"][model][name] = read_group(model, members)
    out["spend_usd"] = round(sum(_SPEND), 6)
    write_json(FIRST, out)
    for model in readers:
        for name in groups:
            block = out["readings"][model][name]
            threshold = out["thresholds"][model]
            flags = sum(1 for p in block.values() if p is not None and p >= threshold)
            print(json.dumps({"model": model, "group": name, "flags": flags,
                              "n": len(block)}))
    return 0


def _flag_names(block: dict[str, float | None], threshold: float) -> set[str]:
    return {name for name, p in block.items() if p is not None and p >= threshold}


def _holdout(names: set[str], salt: str) -> set[str]:
    ordered = sorted(
        names, key=lambda name: hashlib.sha256(f"{salt}:{name}".encode()).hexdigest()
    )
    half = max(HOLDOUT_MIN, len(ordered) // 2)
    return set(ordered[:half]) if len(ordered) > HOLDOUT_MIN else set(ordered)


def cmd_plan(_args) -> int:
    first = read_json(FIRST)
    rows = {str(r["sn_id"]): r for r in snapshot_rows()}
    readers = first["readers"]
    thresholds = first["thresholds"]

    flags: dict[str, set[str]] = {}
    holdouts: dict[str, set[str]] = {}
    for index, model in enumerate(readers):
        merged: set[str] = set()
        for group in ("capped", "accepted_sample"):
            merged |= _flag_names(first["readings"][model][group], thresholds[model])
        flags[model] = merged
        holdouts[model] = _holdout(merged, f"{HOLDOUT_SEED}:{index}:{model}")

    held_out = set().union(*holdouts.values()) if holdouts else set()
    flagged = set().union(*flags.values()) if flags else set()
    repair_flagged = flagged - held_out

    population = {name for name in rows if rows[name].get("docs_stage") != "accepted"}
    repair_population = population - held_out

    name_accepted = {n for n in repair_population if rows[n].get("name_stage") == "accepted"}
    pipeline = sorted(
        n
        for n in name_accepted
        if rows[n].get("docs_stage") in {"pending", "drafted", "reviewed"}
    )
    capped_terminal = sorted(
        n for n in name_accepted if rows[n].get("docs_stage") == "exhausted"
    )
    name_blocked = sorted(n for n in repair_population if n not in name_accepted)
    # accepted documentation the readers flagged must be re-opened through the
    # sanctioned docs edit path
    accepted_flag_repair = sorted(
        n
        for n in repair_flagged
        if rows[n].get("docs_stage") == "accepted"
    )
    # A flagged name is repaired only if the pipeline can reach it: a capped
    # document is terminal at the attempt cap and a name the name axis rejects
    # is terminal there, so neither is re-run.
    repaired_flagged = sorted(
        set(pipeline) | set(accepted_flag_repair)
    )
    terminal_flagged = sorted(set(repair_flagged) - set(repaired_flagged))
    repaired_unflagged = sorted(set(pipeline) - set(flagged))

    plan = {
        "readers": readers,
        "thresholds": thresholds,
        "flags": {m: sorted(flags[m]) for m in readers},
        "holdouts": {m: sorted(holdouts[m]) for m in readers},
        "held_out_union": sorted(held_out),
        "repair_flagged": sorted(repair_flagged),
        "repair_population": sorted(repair_population),
        "pipeline_names": pipeline,
        "capped_terminal": capped_terminal,
        "name_blocked": name_blocked,
        "accepted_flag_repair": accepted_flag_repair,
        "repaired_flagged": repaired_flagged,
        "terminal_flagged": terminal_flagged,
        "repaired_unflagged": repaired_unflagged,
        "counts": {
            "flag_total": len(flagged),
            "repair_flagged": len(repair_flagged),
            "held_out": len(held_out),
            "repair_population": len(repair_population),
            "pipeline_names": len(pipeline),
            "capped_terminal": len(capped_terminal),
            "name_blocked": len(name_blocked),
            "accepted_flag_repair": len(accepted_flag_repair),
            "repaired_flagged": len(repaired_flagged),
            "terminal_flagged": len(terminal_flagged),
            "repaired_unflagged": len(repaired_unflagged),
        },
    }
    write_json(PLAN, plan)
    print(json.dumps(plan["counts"]))
    return 0


def _read_names(model: str, names: list[str], rows: dict[str, dict]) -> dict[str, float | None]:
    return read_group(model, [rows[n] for n in names])


def cmd_second(_args) -> int:
    plan = read_json(PLAN)
    after = RUN / "snapshot-after.jsonl"
    current = (
        [json.loads(line) for line in after.read_text().splitlines()]
        if after.exists()
        else snapshot_rows()
    )
    rows = {str(r["sn_id"]): r for r in current}
    readers = plan["readers"]
    groups = {
        "held_out": sorted(plan["held_out_union"]),
        "repaired": sorted(plan["repaired_flagged"]),
        "accepted_unrepaired": sorted(
            n
            for n in sample_names()
            if n not in set(plan["flags"].get(plan["readers"][0], []))
            and n not in set(plan["flags"].get(plan["readers"][1], []))
        ),
    }
    out: dict[str, Any] = {
        "rules_version": rules_version(),
        "reader_instruction_sha256": sha256_text(reader_instruction()),
        "readers": readers,
        "thresholds": plan["thresholds"],
        "groups": groups,
        "readings": {},
        "spend_usd": 0.0,
    }
    for model in readers:
        out["readings"][model] = {}
        for name, names in groups.items():
            present = [n for n in names if n in rows]
            out["spend_usd_group"] = out.get("spend_usd_group", {})
            out["readings"][model][name] = _read_names(model, present, rows)
            out["spend_usd_group"][f"{model}:{name}"] = round(_SPEND[-1], 6) if _SPEND else 0.0
    out["spend_usd"] = round(sum(_SPEND), 6)
    write_json(SECOND, out)
    return 0


def _run(command: list[str], log: Path) -> int:
    import subprocess

    with log.open("a", encoding="utf-8") as handle:
        handle.write("\n# command: " + " ".join(command) + "\n")
        handle.flush()
        result = subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT)
        handle.write(f"EXIT={result.returncode}\n")
    return result.returncode


def _finished_edit_blocks(text: str) -> set[str]:
    """Names whose sn edit block reached EXIT=0 in a resumed log."""
    done: set[str] = set()
    for block in text.split("# command: ")[1:]:
        head = block.split("\n", 1)[0]
        if " sn edit " not in head:
            continue
        name = head.split(" sn edit ", 1)[1].split()[0]
        if re.search(r"^EXIT=0$", block, flags=re.MULTILINE):
            done.add(name)
    return done


def cmd_repair(args) -> int:
    plan = read_json(PLAN)
    log = RUN / "repair-log.txt"
    prior = log.read_text(encoding="utf-8") if getattr(args, "resume", False) and log.exists() else ""
    if not prior:
        log.write_text("", encoding="utf-8")
    python = ["uv", "run", "--no-sync", "iter-codex"]

    outcomes: dict[str, Any] = {"pipeline": [], "edits": [], "spend_usd": 0.0}
    names = plan["pipeline_names"]
    chunk = 40
    batches_done = len(re.findall(r"^# command: .* sn run --docs-only", prior, flags=re.MULTILINE))
    for start in range(0, len(names), chunk):
        if start // chunk < batches_done:
            outcomes["pipeline"].append({"exit": 0, "skipped_resumed": True})
            continue
        batch = names[start : start + chunk]
        budget = max(2.0, args.cost * len(batch) / max(1, len(names)))
        command = python + [
            "sn", "run", "--docs-only", "--skip-global-maintenance",
            *[tok for name in batch for tok in ("--name", name)],
            "-c", f"{budget:.2f}", "-t", str(args.minutes),
            "--rotation-cap", "3",
        ]
        code = _run(command, log)
        outcomes["pipeline"].append(
            {"exit": code, "names": len(batch), "cost_limit": round(budget, 2)}
        )
        print(json.dumps({"pipeline_batch": len(batch), "exit": code}), flush=True)

    edits = plan["accepted_flag_repair"]
    done = _finished_edit_blocks(prior)
    for name in edits:
        if name in done:
            outcomes["edits"].append({"name": name, "skipped_resumed": True})
            continue
        command = python + [
            "sn", "edit", name,
            "--hint", "Independent reading judged this documentation unacceptable: restate the quantity so it matches the name, its unit and every binding source description, with no scope narrower than its sources and no physics they do not support.",
            "--axis", "docs",
            "--reason", "Independent description reading flagged the documentation as not covering every source its name is bound to.",
            "-c", "1",
        ]
        code = _run(command, log)
        outcomes["edits"].append({"name": name, "exit": code})
        write_json(RUN / "repair-outcomes.json", outcomes)
        if code != 0:
            print(json.dumps({"edit_failed": name, "exit": code}), flush=True)
    write_json(RUN / "repair-outcomes.json", outcomes)
    return 0


def _share(block: dict[str, float | None], names: list[str], threshold: float) -> dict:
    present = [block[n] for n in names if block.get(n) is not None]
    hits = sum(1 for p in present if p >= threshold)
    return wilson(hits, len(present))


def _deltas(
    before: dict[str, float | None],
    after: dict[str, float | None],
    names: list[str],
    threshold: float,
) -> list[int]:
    out = []
    for name in names:
        b = before.get(name)
        a = after.get(name)
        if b is None or a is None:
            continue
        out.append(int(a >= threshold) - int(b >= threshold))
    return out


def _mean(values: list[int]) -> float | None:
    return sum(values) / len(values) if values else None


def _bootstrap_two(a: list[int], b: list[int], seed: int) -> dict[str, Any]:
    """95% interval on mean(a) − mean(b), each group resampled independently."""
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
        "high": draws[int(0.975 * len(draws))],
        "n_a": len(a),
        "n_b": len(b),
        "seed": seed,
    }


def _bootstrap_one(values: list[int], seed: int) -> dict[str, Any]:
    if not values:
        return {"point": wilson(0, 0), "low": None, "high": None, "n": 0}
    rng = random.Random(seed)
    n = len(values)
    means = sorted(
        sum(rng.choice(values) for _ in range(n)) / n for _ in range(4000)
    )
    return {
        "point": sum(values) / n,
        "low": means[int(0.025 * len(means))],
        "high": means[int(0.975 * len(means))],
        "n": n,
    }


def cmd_census_after(_args) -> int:
    """Re-read every live name after the repair pass, for the end state."""
    import datetime

    rows = live_rows()
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    (RUN / "snapshot-after.jsonl").write_text(text, encoding="utf-8")
    by_stage: dict[str, int] = {}
    for row in rows:
        key = row.get("docs_stage") or "<null>"
        by_stage[key] = by_stage.get(key, 0) + 1
    census = {
        "node": "decision-reading-lifts-sn-quality-s28",
        "rules_version": rules_version(),
        "observed_at": datetime.datetime.now(datetime.UTC).isoformat(),
        "live_names": len(rows),
        "docs_stage": by_stage,
        "accepted": sum(1 for r in rows if r.get("docs_stage") == "accepted"),
    }
    write_json(RUN / "census-after.json", census)
    print(json.dumps(census))
    return 0


def _repair_spend(log: Path) -> float:
    if not log.is_file():
        return 0.0
    total = 0.0
    for match in re.finditer(r"cost_spent\s*[│|]?\s*([0-9]+(?:\.[0-9]+)?)", log.read_text()):
        total += float(match.group(1))
    return total


def _pool_totals(log: Path) -> dict[str, Any]:
    if not log.is_file():
        return {}
    totals: dict[str, dict[str, float]] = {}
    for match in re.finditer(
        r"pool=(\w+) processed=(\d+) spent=\$([0-9.]+)", log.read_text()
    ):
        block = totals.setdefault(match.group(1), {"processed": 0.0, "spend_usd": 0.0})
        block["processed"] += int(match.group(2))
        block["spend_usd"] += float(match.group(3))
    return totals


def _end_state(rows: dict[str, dict[str, Any]]) -> dict[str, Any]:
    accepted = []
    other = []
    for sn_id in sorted(rows):
        row = rows[sn_id]
        docs_stage = row.get("docs_stage")
        if docs_stage == "accepted":
            accepted.append(sn_id)
            continue
        name_stage = row.get("name_stage")
        if name_stage != "accepted":
            reason = f"name stage {name_stage}"
        elif docs_stage == "exhausted":
            reason = "terminal at the documentation attempt cap"
        elif docs_stage is None:
            reason = "no documentation stage"
        else:
            reason = f"documentation stage {docs_stage} after the pass"
        other.append(
            {
                "sn_id": sn_id,
                "name_stage": name_stage,
                "docs_stage": docs_stage,
                "reason": reason,
                "generate_docs_count": row.get("generate_docs_count"),
                "review_docs_count": row.get("review_docs_count"),
                "refine_docs_count": row.get("refine_docs_count"),
            }
        )
    return {"accepted": len(accepted), "not_accepted": len(other), "names": other}


def draw_figure(record: dict[str, Any], path: Path) -> dict[str, Any]:
    """Defect share before and after, repaired against held out, per reader."""
    import matplotlib.pyplot as plt

    from iter_codex.plotting.style import SUBJECT, save_figure, use_style

    use_style()
    readers = record["comparison"]["readers"]
    figure, axis = plt.subplots(figsize=(14, 4.6))
    tick = 0
    for reader, block in readers.items():
        for offset, group in enumerate(("repaired", "held_out")):
            centre = tick + offset * 0.34
            share = block[group]
            colour = SUBJECT if group == "repaired" else "#929292"
            before = share["before"]
            after = share["after"]
            before_x = centre - 0.085
            after_x = centre + 0.085
            axis.plot([before_x, before_x], [before["low"], before["high"]],
                      color="#929292", linewidth=1.2)
            axis.plot([before_x], [before["point"]], color="white", marker="o",
                      markersize=7, markeredgecolor="#929292", markeredgewidth=1.4,
                      linestyle="none", zorder=3)
            axis.plot([after_x, after_x], [after["low"], after["high"]],
                      color=colour, linewidth=1.2)
            axis.plot([after_x], [after["point"]], color=colour, marker="o",
                      markersize=8, linestyle="none", zorder=4)
        tick += 1.0
    axis.set_xticks([i for i in range(len(readers))])
    axis.set_xticklabels(list(readers))
    axis.set_ylabel("defect share")
    axis.set_xlim(-0.35, len(readers) - 0.35)
    axis.set_ylim(-0.04, 1.08)
    axis.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    axis.spines[["top", "right"]].set_visible(False)
    figure.subplots_adjust(left=0.08, right=0.99, bottom=0.14, top=0.80)
    figure.legend(
        handles=[
            plt.Line2D([], [], color="white", marker="o", markersize=7,
                       markeredgecolor="#929292", markeredgewidth=1.4, label="before"),
            plt.Line2D([], [], color=SUBJECT, marker="o", markersize=8, label="repaired, after"),
            plt.Line2D([], [], color="#929292", marker="o", markersize=8, label="held out, after"),
        ],
        loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=3, frameon=False,
    )
    receipt = save_figure(figure, path)
    plt.close(figure)
    return receipt


def _f3(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def _interval(block: dict[str, Any]) -> str:
    return f"{_f3(block['low'])}\u2013{_f3(block['high'])}"


def _count_word(value: int) -> str:
    words = {0: "No", 1: "One", 2: "Two", 3: "Three", 4: "Four",
             5: "Five", 6: "Six", 7: "Seven", 8: "Eight", 9: "Nine"}
    return words.get(value, str(value))


def _table_rows(rows: list[str]) -> str:
    return "\n".join(rows)


def cmd_fragment(args) -> int:
    """Render the evidence document from the receipt, so no count is typed."""
    import collections

    record = read_json(RECORD)
    template = (FRAGMENTS / "decision-reading-lifts-sn-quality-s28.html.tmpl").read_text(
        encoding="utf-8"
    )
    suite_path = Path(args.suite_log)
    suite_text = suite_path.read_text(encoding="utf-8", errors="replace")
    first_line = next(line for line in suite_text.splitlines() if line.strip())
    revision = re.search(r"\brev(?:ision)?\b[^0-9A-Za-z]{0,8}([0-9a-fA-F]{7,64})", first_line)
    summary = next(
        (line.strip() for line in reversed(suite_text.splitlines())
         if "passed" in line and "=" in line),
        "no summary line",
    )
    summary = re.sub(r"^=+\s*|\s*=+$", "", summary)

    before = record["census_before"]
    after = record["census_after"]
    repair = record["repair"]
    reliability = record["reliability"]
    readers = list(record["comparison"]["readers"])
    chosen = set(readers)

    stages = ["accepted", "exhausted", "pending", "reviewed", "drafted", "<null>"]
    labels = {"<null>": "no stage", "exhausted": "exhausted (terminal at the attempt cap)"}
    census_rows = _table_rows([
        f"<tr><td>{labels.get(s, s)}</td><td>{before['docs_stage_counts'].get(s, 0)}</td>"
        f"<td>{after['docs_stage'].get(s, 0)}</td></tr>"
        for s in stages
    ] + [
        f"<tr><td>live names</td><td>{before['live_total']}</td>"
        f"<td>{after['live_names']}</td></tr>"
    ])

    ordered = sorted(
        reliability["readers"].items(),
        key=lambda item: item[1]["planted_detection"]["point"],
        reverse=True,
    )
    reader_rows = _table_rows([
        f"<tr><td>{model}</td><td>{_f3(block['threshold'])}</td>"
        f"<td>{block['planted_detection']['successes']}/{block['planted_detection']['total']}"
        f" = {_f3(block['planted_detection']['point'])}</td>"
        f"<td>{_f3(block['natural_flag_rate']['point'])} "
        f"({_interval(block['natural_flag_rate'])})</td>"
        f"<td>{'yes' if model in chosen else 'no'}</td></tr>"
        for model, block in ordered
    ])

    first_rows = _table_rows([
        f"<tr><td>{model}</td>"
        f"<td>{_f3(block['capped']['point'])} ({_interval(block['capped'])}), "
        f"{block['capped']['successes']}/{block['capped']['total']}</td>"
        f"<td>{_f3(block['accepted_sample']['point'])} "
        f"({_interval(block['accepted_sample'])}), "
        f"{block['accepted_sample']['successes']}/{block['accepted_sample']['total']}</td></tr>"
        for model, block in record["first_reading"]["shares"].items()
    ])

    repair_rows = _table_rows([
        f"<tr><td>{label}</td><td>{value}</td></tr>" for label, value in (
            ("flagged by at least one reader", repair["flag_total"]),
            ("held out from repair (union of both readers' halves)", repair["held_out"]),
            ("flagged and not held out", repair["repair_flagged"]),
            ("of those, accepted documents re-steered as docs edits",
             repair["accepted_flag_repair"]),
            ("of those, already terminal at the attempt cap", repair["terminal_flagged"]),
            ("unaccepted names sent through the pools (no before reading)",
             repair["pipeline_names"]),
            ("already terminal at the attempt cap before the pass",
             repair["capped_terminal"]),
            ("could not be opened by the pipeline", repair["name_blocked"]),
        )
    ])

    comparison_rows = []
    for model in readers:
        block = record["comparison"]["readers"][model]
        for offset, (label, group) in enumerate(
            (("repaired", "repaired"), ("held out", "held_out"))
        ):
            share = block[group]
            lead = f'<td rowspan="3">{model}</td>' if offset == 0 else ""
            paired = share["change"].get("n", share["n"])
            comparison_rows.append(
                f"<tr>{lead}<td>{label}</td><td>{paired}</td>"
                f"<td>{_f3(share['before']['point'])}</td>"
                f"<td>{_f3(share['after']['point'])}</td>"
                f"<td>{_f3(share['change']['point'])} ({_interval(share['change'])})</td></tr>"
            )
        improvement = block["improvement"]
        comparison_rows.append(
            f"<tr><td>difference in differences</td>"
            f"<td>{improvement['n_a']} / {improvement['n_b']}</td><td></td><td></td>"
            f"<td>{_f3(improvement['point'])} ({_interval(improvement)})</td></tr>"
        )
    comparison_rows = _table_rows(comparison_rows)

    control = record["negative_control"]
    union = record["agreement"]["union_improvement_by_reader"]
    union_n = record["comparison"]["readers"][readers[0]]["union_n"]
    control_rows = _table_rows([
        f"<tr><td>held-out change (n)</td><td>{_f3(control[readers[0]]['held_out_change']['point'])} "
        f"(n={control[readers[0]]['held_out_change']['n']}), interval "
        f"{_interval(control[readers[0]]['held_out_change'])}</td>"
        f"<td>{_f3(control[readers[1]]['held_out_change']['point'])} "
        f"(n={control[readers[1]]['held_out_change']['n']}), interval "
        f"{_interval(control[readers[1]]['held_out_change'])}</td></tr>",
        f"<tr><td>untouched accepted change (n)</td>"
        f"<td>{_f3(control[readers[0]]['accepted_untouched_change']['point'])} "
        f"(n={control[readers[0]]['accepted_untouched_change']['n']}), interval "
        f"{_interval(control[readers[0]]['accepted_untouched_change'])}</td>"
        f"<td>{_f3(control[readers[1]]['accepted_untouched_change']['point'])} "
        f"(n={control[readers[1]]['accepted_untouched_change']['n']}), interval "
        f"{_interval(control[readers[1]]['accepted_untouched_change'])}</td></tr>",
        f"<tr><td>union improvement, both readers' flags against both holdouts</td>"
        f"<td>{_f3(union[readers[0]])} "
        f"({union_n['repaired']} repaired / {union_n['held_out']} held out)</td>"
        f"<td>{_f3(union[readers[1]])} "
        f"({union_n['repaired']} repaired / {union_n['held_out']} held out)</td></tr>",
    ])

    after_only = record["repaired_without_before"]
    end_reasons = collections.Counter(
        name["reason"] for name in record["end_state"]["names"]
    )
    end_rows = _table_rows(
        [f"<tr><td>{reason}</td><td>{count}</td></tr>"
         for reason, count in end_reasons.most_common()]
        + [f"<tr><td>total</td><td>{record['end_state']['not_accepted']}</td></tr>"]
    )

    spend = record["spend"]
    pools = repair["pools"]
    jev = record["comparison"]["readers"][readers[1]]
    gemini = record["comparison"]["readers"][readers[0]]
    jev_held = abs(jev["held_out"]["change"]["point"])
    gemini_rep = abs(gemini["repaired"]["change"]["point"])

    values = {
        "census_after_live": after["live_names"],
        "repair_population": before["repair_population"],
        "live_loss": before["live_total"] - after["live_names"],
        "live_loss_word": _count_word(before["live_total"] - after["live_names"]),
        "accepted_gain": after["accepted"] - before["accepted"],
        "end_accepted": record["end_state"]["accepted"],
        "end_not_accepted": record["end_state"]["not_accepted"],
        "end_cap": end_reasons.get("terminal at the documentation attempt cap", 0),
        "census_rows": census_rows,
        "reader_rows": reader_rows,
        "first_rows": first_rows,
        "repair_rows": repair_rows,
        "comparison_rows": comparison_rows,
        "control_rows": control_rows,
        "end_rows": end_rows,
        "planted_total": reliability["design"]["planted"],
        "natural_total": reliability["design"]["natural"],
        "natural_budget": reliability["design"]["natural_budget"],
        "planted_floor": reliability["design"]["plant_detection_floor"],
        "natural_ceiling": reliability["design"]["natural_ceiling"],
        "readers_calibrated": len(reliability["readers"]),
        "readers_passed": sum(1 for b in reliability["readers"].values() if b["reliable"]),
        "chosen_readers": " and ".join(f"<code>{m}</code>" for m in readers),
        "capped_total": before["docs_stage_counts"].get("exhausted", 0),
        "sample_total": len(record["first_reading"]["groups"]["accepted_sample"]),
        "flag_total": repair["flag_total"],
        "held_out": repair["held_out"],
        "repair_flagged": repair["repair_flagged"],
        "accepted_flag_repair": repair["accepted_flag_repair"],
        "terminal_flagged": repair["terminal_flagged"],
        "pipeline_names": repair["pipeline_names"],
        "capped_terminal": repair["capped_terminal"],
        "name_blocked": repair["name_blocked"],
        "jev_held_pp": f"{jev_held * 100:.1f}",
        "jev_untouched_pp": f"{abs(control[readers[1]]['accepted_untouched_change']['point']) * 100:.1f}",
        "gemini_repaired_pp": f"{round(gemini_rep * 100, 1):g}",
        "jev_ratio": (f"{abs(jev['repaired']['change']['point']) / jev_held:.1f}"
                      if jev_held else "n/a"),
        "agreement_gap_pp": f"{record['agreement']['gap'] * 100:.1f}",
        "agreement_tolerance": "10",
        "union_repaired": union_n["repaired"],
        "union_held": union_n["held_out"],
        "union_gemini": _f3(union[readers[0]]),
        "union_jev": _f3(union[readers[1]]),
        "after_only_total": after_only[readers[0]]["total"],
        "after_gemini": f"{_f3(after_only[readers[0]]['point'])}, {_interval(after_only[readers[0]])}",
        "after_gemini_successes": after_only[readers[0]]["successes"],
        "after_gemini_total": after_only[readers[0]]["total"],
        "after_jev": f"{_f3(after_only[readers[1]]['point'])}, {_interval(after_only[readers[1]])}",
        "after_jev_successes": after_only[readers[1]]["successes"],
        "after_jev_total": after_only[readers[1]]["total"],
        "spend_total": f"{spend['total_usd']:.2f}",
        "spend_ceiling": f"{spend['ceiling_usd']:.0f}",
        "spend_cal": f"{spend['calibration_usd']:.2f}",
        "spend_first": f"{spend['first_reading_usd']:.2f}",
        "spend_second": f"{spend['second_reading_usd']:.2f}",
        "spend_repair": f"{spend['repair_usd']:.2f}",
        "spend_gen": f"{pools['generate_docs']['spend_usd']:.2f}",
        "spend_rev": f"{pools['review_docs']['spend_usd']:.2f}",
        "spend_ref": f"{pools['refine_docs']['spend_usd']:.2f}",
        "suite_revision": revision.group(1) if revision else "unknown",
        "suite_partition": args.partition,
        "suite_summary": summary,
    }
    text = template
    for key, value in values.items():
        text = text.replace("{{" + key + "}}", str(value))
    missing = sorted(set(re.findall(r"\{\{(\w+)\}\}", text)))
    if missing:
        raise SystemExit(f"unfilled template tokens: {missing}")
    (FRAGMENTS / "decision-reading-lifts-sn-quality-s28.html").write_text(
        text, encoding="utf-8"
    )
    print(json.dumps({"fragment": "decision-reading-lifts-sn-quality-s28.html",
                      "suite_revision": values["suite_revision"]}))
    return 0


def cmd_result(_args) -> int:
    cal = read_json(CALIBRATION)
    first = read_json(FIRST)
    plan = read_json(PLAN)
    second = read_json(SECOND)
    after = {
        str(row["sn_id"]): row
        for row in (
            json.loads(line)
            for line in (RUN / "snapshot-after.jsonl").read_text().splitlines()
        )
    }
    readers = first["readers"]
    thresholds = first["thresholds"]
    held = set(plan["held_out_union"])
    repaired = set(plan["repaired_flagged"])

    comparison: dict[str, Any] = {"readers": {}}
    union_before: dict[str, dict[str, float | None]] = {}
    union_after: dict[str, dict[str, float | None]] = {}
    for reader in readers:
        threshold = thresholds[reader]
        before = dict(first["readings"][reader]["capped"])
        before.update(first["readings"][reader]["accepted_sample"])
        after_block = dict(second["readings"][reader]["held_out"])
        after_block.update(second["readings"][reader]["repaired"])
        after_block.update(second["readings"][reader].get("accepted_unrepaired", {}))
        union_before[reader] = before
        union_after[reader] = after_block
        flagged = set(plan["flags"][reader])
        repaired_r = sorted(flagged & repaired)
        held_r = sorted(flagged & held)
        d_rep = _deltas(before, after_block, repaired_r, threshold)
        d_held = _deltas(before, after_block, held_r, threshold)
        improvement = _bootstrap_two(d_rep, d_held, SAMPLE_SEED + 31)
        repaired_block = {
            "before": _share(before, repaired_r, threshold),
            "after": _share(after_block, repaired_r, threshold),
            "change": _bootstrap_one(d_rep, SAMPLE_SEED + 32),
        }
        held_block = {
            "before": _share(before, held_r, threshold),
            "after": _share(after_block, held_r, threshold),
            "change": _bootstrap_one(d_held, SAMPLE_SEED + 33),
        }
        # the union of repaired flagged names, against the union of readers'
        # holdouts, both read again by both readers
        union_rep = sorted(set().union(*[set(plan["flags"][r]) for r in readers]) & repaired)
        union_held = sorted(held)
        d_union_rep = _deltas(before, after_block, union_rep, threshold)
        d_union_held = _deltas(before, after_block, union_held, threshold)
        comparison["readers"][reader] = {
            "threshold": threshold,
            "repaired": {**repaired_block, "n": len(repaired_r)},
            "held_out": {**held_block, "n": len(held_r)},
            "improvement": improvement,
            "union_improvement": _mean(d_union_rep) - _mean(d_union_held)
            if d_union_rep and d_union_held
            else None,
            "union_n": {"repaired": len(d_union_rep), "held_out": len(d_union_held)},
        }

    control = {}
    for reader in readers:
        threshold = thresholds[reader]
        before = union_before[reader]
        after_block = union_after[reader]
        flags = set(plan["flags"][reader])
        held_r = sorted(flags & held)
        accepted_unrepaired = [
            n for n in second["groups"]["accepted_unrepaired"] if n in after_block
        ]
        control[reader] = {
            "held_out_change": _bootstrap_one(
                _deltas(before, after_block, held_r, threshold), SAMPLE_SEED + 41
            ),
            "accepted_untouched_change": _bootstrap_one(
                _deltas(before, after_block, accepted_unrepaired, threshold),
                SAMPLE_SEED + 42,
            ),
        }

    after_only = {}
    for reader in readers:
        threshold = thresholds[reader]
        group = plan["repaired_unflagged"]
        block = second["readings"][reader].get("repaired", {})
        after_only[reader] = _share(block, group, threshold)

    points = [
        block["union_improvement"]
        for block in comparison["readers"].values()
        if block["union_improvement"] is not None
    ]
    agreement_gap = max(points) - min(points) if len(points) > 1 else None

    census_before = read_json(CENSUS)
    census_after = (
        read_json(RUN / "census-after.json")
        if (RUN / "census-after.json").is_file()
        else None
    )
    end_state = _end_state(after) if after else None

    spend = {
        "calibration_usd": cal.get("spend_usd"),
        "first_reading_usd": first.get("spend_usd"),
        "second_reading_usd": second.get("spend_usd"),
        "repair_usd": _repair_spend(RUN / "repair-log.txt"),
    }
    spend["total_usd"] = sum(v for v in spend.values() if isinstance(v, (int, float)))
    spend["ceiling_usd"] = 45.0

    record: dict[str, Any] = {
        "node": "decision-reading-lifts-sn-quality-s28",
        "rules_version": rules_version(),
        "reader_instruction_sha256": cal["design"]["reader_instruction_sha256"],
        "reliability": {
            "design": cal["design"],
            "readers": {
                model: {
                    "threshold": block["threshold"],
                    "planted_detection": block["planted_detection"],
                    "natural_flag_rate": block["natural_flag_rate"],
                    "reliable": block["reliable"],
                }
                for model, block in cal["readers"].items()
            },
            "chosen": readers,
        },
        "census_before": census_before,
        "census_after": census_after,
        "first_reading": {
            "groups": first["groups"],
            "shares": {
                reader: {
                    group: _share(block, list(block), thresholds[reader])
                    for group, block in first["readings"][reader].items()
                }
                for reader in readers
            },
        },
        "repair": {
            **plan["counts"],
            "spend_usd": spend["repair_usd"],
            "pools": _pool_totals(RUN / "repair-log.txt"),
        },
        "second_reading": {
            "groups": {name: len(members) for name, members in second["groups"].items()},
        },
        "comparison": comparison,
        "agreement": {
            "union_improvement_by_reader": {
                reader: comparison["readers"][reader]["union_improvement"]
                for reader in readers
            },
            "gap": agreement_gap,
            "agree_within_10_points": None if agreement_gap is None else agreement_gap <= 0.10,
        },
        "negative_control": control,
        "repaired_without_before": after_only,
        "end_state": end_state,
        "spend": spend,
    }
    write_json(RECORD, record)

    figure_dir = ROOT / "docs/figures/decision-reading-lifts-sn-quality/decision-reading-lifts-sn-quality-s28"
    figure_dir.mkdir(parents=True, exist_ok=True)
    figure_path = figure_dir / "defect-share-by-reader.svg"
    receipt = draw_figure(record, figure_path)
    print(json.dumps({"figure": str(figure_path), "receipt": receipt}, default=str))
    print(json.dumps({"record": str(RECORD), "spend": spend["total_usd"]}))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("census", "census-after", "calibrate", "first", "plan", "second", "result"):
        sub.add_parser(name)
    repair = sub.add_parser("repair")
    repair.add_argument("--cost", type=float, default=30.0)
    repair.add_argument("--minutes", type=float, default=90.0)
    repair.add_argument("--resume", action="store_true")
    fragment = sub.add_parser("fragment")
    fragment.add_argument("--suite-log", default=str(RUN / "logs" / "suite-head.log"))
    fragment.add_argument("--partition", default="all_debug")
    args = parser.parse_args()
    return globals()["cmd_" + args.command.replace("-", "_")](args)


if __name__ == "__main__":
    raise SystemExit(main())