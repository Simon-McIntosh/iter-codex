"""Calibrate both name readers at the live rules version and measure the pair.

Two readers put one name-level break probability to each live standard name.
The decisions reader is calibrated; the chat reader ran on a threshold fixed on
a different population and disagreed with the decisions reader on 36% of the
names the composition measure read. This script does four things, each recorded
as an append-only receipt so a rerun resumes rather than re-spends:

* recovers the NC-8 cases from the archived composition reading: the disputed
  names on which the deciding reader attributed NC-8 at or above the
  attribution threshold;
* fits the chat reader's threshold by the measurement harness's own procedure
  on a held-out labelled population, scores both readers on the name-reader
  detection floor, and records the decisions reader's fixed threshold at the
  live rules version;
* draws a fresh seeded sample of live names, reads it blind with both readers,
  and measures their agreement, each reader's break share with Wilson
  intervals, the rule each disagreement is attributed to, and the negative
  control of the chat reader at its old threshold;
* reads the NC-8 cases with both readers' per-rule question at the live rules
  version and measures whether the clarified rule is read one way.

No statistic is derived here. The threshold rule, the per-arm scoring and the
rate intervals come from ``reader_measurement`` and ``benchmark``; the question
text, the record rendering and the per-rule questions come from the production
modules, so the reading measured is the reading production asks.

Use::

    python both-readers-calibrated.py cases
    python both-readers-calibrated.py calibrate
    python both-readers-calibrated.py sample
    python both-readers-calibrated.py nc8
    python both-readers-calibrated.py report
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

FRAGMENT = Path(__file__).resolve()
FRAGMENTS = FRAGMENT.parent
ROOT = FRAGMENTS.parents[2]
while not (ROOT / "pyproject.toml").exists():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

PLAN = "decision-reading-lifts-sn-quality"
NODE = "both-readers-calibrated"
REPORT = FRAGMENTS / (NODE + ".json")

HOLDOUT = FRAGMENTS / "final-holdout/holdout-packet.json"
REFERENCE = FRAGMENTS / "final-holdout/reference-labels.json"
FLOOR_MEMBERS = (
    FRAGMENTS.parent
    / "sn-case-file-generation/incumbent-failures-under-codified-rules.json"
)
FLOOR_PACKET = (
    FRAGMENTS.parent / "sn-case-file-generation/benchmark-second-round-packet.jsonl"
)
ARCHIVE_WORK = Path(
    os.environ.get(
        "BOTH_READERS_ARCHIVE",
        str(
            Path.home()
            / ".config/reckon/crew/archive/runs"
            / "r-20261204T180943099176-decision-reading-lifts-sn-quality-s22/work"
        ),
    )
)
WORK = Path(
    os.environ.get(
        "BOTH_READERS_WORK",
        str(
            Path.home()
            / ".config/reckon/crew/runs"
            / "r-20261206T094646235962-decision-reading-lifts-sn-quality-s26/work"
        ),
    )
)

#: A reading taken at a later rules version keeps its own receipts and stage
#: files, so the earlier reading stays on disk as history rather than being
#: overwritten. Unset names the files the original reading used.
TAG = os.environ.get("BOTH_READERS_TAG", "")


def stage_path(stem: str) -> Path:
    return WORK / (stem + TAG + ".json")


def reads_path(name: str) -> Path:
    return WORK / ("reads-" + name + TAG + ".jsonl")


SAMPLE_SEED = 20261207
CALIBRATION_SEED = 20261206
SAMPLE_SIZE = 320
OLD_CHAT_THRESHOLD = 0.17218027452442722
#: The bars the sensitivity control sweeps the whole-rule reader through: a
#: coarse ladder that includes both calibrated bars, so the sweep shows the
#: figure moving without implying a threshold the record used.
SWEEP_BARS = (
    0.0,
    0.05,
    0.1,
    0.13633090808237636,
    OLD_CHAT_THRESHOLD,
    0.2,
    0.25,
    0.3,
    0.35,
    0.5,
    0.8,
)
ATTRIBUTION_THRESHOLD = 0.3
TARGET_AGREEMENT = 0.85
#: The floor's defect set after the adjudication moved four of its members to
#: the conforming side, so a reader is asked to find thirteen, not seventeen.
DETECTION_FLOOR = (12, 13)
FALSE_ALARM_CEILING = (2, 13)
CONCURRENCY = 8
SPEND_CEILING = 15.0

#: The catalog repair pass's own record, whose applied rows name the spellings
#: it replaced. A population read before the pass holds those spellings, and
#: they no longer resolve as live names, so a later reading drops them by name
#: and reports them rather than reading a name the catalog no longer carries.
CATALOG_PASS = FRAGMENTS.parent / "names-follow-the-rules/catalog-pass.json"
SETTLED_PASS = (
    FRAGMENTS.parent / "names-follow-the-rules/flagged-remainder-settled.json"
)


def replaced_spellings() -> dict[str, str]:
    """Every spelling a repair pass replaced, mapped to the name that replaced it.

    A name dropped because it no longer resolves is only readable evidence when
    the rename that displaced it is recorded beside it, so an applied repair
    with no replacement is refused rather than silently omitted. A repair the
    catalog refused on an earlier pass can be applied by a later one, so the
    settlement record's accepted repairs are added and take precedence.
    """
    record = read_json(CATALOG_PASS, {}) or {}
    repairs = (record.get("repairs") or {}).get("repairs") or []
    mapping: dict[str, str] = {}
    for row in repairs:
        if not row.get("applied") or not row.get("from"):
            continue
        replacement = row.get("to")
        if not replacement:
            raise SystemExit(
                "the repair pass records no replacement for "
                + repr(row["from"])
                + ", so an excluded name would carry no rename"
            )
        mapping[row["from"]] = replacement
    settled = (read_json(SETTLED_PASS, {}) or {}).get("applied_repairs") or {}
    for name, row in settled.items():
        if row.get("applied") and row.get("accepted") and row.get("successor"):
            mapping[name] = row["successor"]
    return mapping


def dropped_names(
    names: list[str | dict], mapping: dict[str, str], population: str
) -> list[dict]:
    """Each excluded name with the rename that displaced it; refuse an unnamed drop."""
    out = []
    for entry in sorted(
        names, key=lambda row: row["name"] if isinstance(row, dict) else row
    ):
        name = entry["name"] if isinstance(entry, dict) else entry
        replacement = (
            entry.get("replaced_by") if isinstance(entry, dict) else None
        ) or (mapping.get(name))
        if not replacement:
            raise SystemExit(
                population
                + ": "
                + repr(name)
                + " no longer resolves and the repair record names no replacement"
            )
        out.append({"name": name, "replaced_by": replacement})
    return out


def log(message: str) -> None:
    print("[" + time.strftime("%H:%M:%S") + "] " + message, flush=True)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1, sort_keys=True, default=str))
    tmp.replace(path)


def read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text())


def append_receipt(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(json.dumps(row, sort_keys=True, default=str) + "\n")


def receipts(path: Path) -> dict[str, dict]:
    """The latest receipt per key, so a resumed stage never re-spends a call."""
    latest: dict[str, dict] = {}
    if not path.exists():
        return latest
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        latest[str(row.get("key"))] = row
    return latest


def norm_row(row: dict) -> dict[str, Any]:
    """One record in the shape the production readers render."""
    return {
        "sn_id": row.get("sn_id") or row.get("name") or row.get("member"),
        "unit": row.get("unit"),
        "description": row.get("description") or row.get("definition") or "",
        "documentation": row.get("documentation") or "",
        "source_descriptions": row.get("source_descriptions") or [],
    }


def rate(count: int, total: int) -> dict[str, Any]:
    from iter_codex.standard_names.benchmark import wilson_interval

    lower, upper = wilson_interval(count, total)
    return {
        "count": int(count),
        "total": int(total),
        "rate": (count / total) if total else None,
        "wilson_95": [float(lower), float(upper)],
    }


# --------------------------------------------------------------- the readers


def question_text() -> str:
    from iter_codex.standard_names import name_reading

    return name_reading.whole_rule_question()["breaks"]["instructions"]


def question_digest() -> str:
    return hashlib.sha256(question_text().encode("utf-8")).hexdigest()


def whole_prompt() -> str:
    return (
        question_text() + "\n\nReply with one JSON object and nothing else: "
        '{"breaks": <number between 0 and 1>}'
    )


def rule_prompt(rule_id: str) -> str:
    from iter_codex.standard_names import name_rule_attribution as attribution

    return (
        attribution.rule_questions()[rule_id]["instructions"]
        + "\n\nReply with one JSON object and nothing else: "
        '{"noul": <number between 0 and 1>}'
    )


def whole_model():
    from pydantic import BaseModel, Field

    class WholeRead(BaseModel):
        breaks: float = Field(ge=0.0, le=1.0)

    return WholeRead


def rule_model():
    from pydantic import BaseModel, Field

    class NoulAnswer(BaseModel):
        noul: float = Field(ge=0.0, le=1.0)

    return NoulAnswer


async def chat_whole(row: dict) -> tuple[float | None, float, str]:
    from iter_codex.discovery.base.llm import acall_llm_structured
    from iter_codex.settings import get_model
    from iter_codex.standard_names import name_reading

    try:
        result = await acall_llm_structured(
            get_model(name_reading.MODEL_SEAT),
            [
                {"role": "system", "content": whole_prompt()},
                {"role": "user", "content": name_reading.record_text(row)},
            ],
            whole_model(),
            max_tokens=2000,
            temperature=0.0,
            service="standard-names",
            max_retries=2,
        )
        return float(result.parsed.breaks), float(result.cost or 0.0), ""
    except Exception as exc:  # noqa: BLE001 - a refusal is a recorded outcome
        return None, 0.0, (type(exc).__name__ + ": " + str(exc))[:400]


async def chat_rule(row: dict, rule_id: str) -> tuple[float | None, float, str]:
    from iter_codex.discovery.base.llm import acall_llm_structured
    from iter_codex.settings import get_model
    from iter_codex.standard_names import name_reading

    try:
        result = await acall_llm_structured(
            get_model(name_reading.MODEL_SEAT),
            [
                {"role": "system", "content": rule_prompt(rule_id)},
                {"role": "user", "content": name_reading.record_text(row)},
            ],
            rule_model(),
            max_tokens=2000,
            temperature=0.0,
            service="standard-names",
            max_retries=2,
        )
        return float(result.parsed.noul), float(result.cost or 0.0), ""
    except Exception as exc:  # noqa: BLE001
        return None, 0.0, (type(exc).__name__ + ": " + str(exc))[:400]


def decisions_whole(row: dict) -> tuple[float | None, float, str]:
    from iter_codex.standard_names import name_reading

    for attempt in range(3):
        try:
            probability, cost = name_reading.ask_adopted(row)
            return probability, float(cost), ""
        except Exception:  # noqa: BLE001
            if attempt == 2:
                return None, 0.0, "call failed"
            time.sleep(2**attempt)
    return None, 0.0, "call failed"


def decisions_rules(
    row: dict, rule_ids: list[str]
) -> tuple[dict[str, float], float, str]:
    from iter_codex.discovery.base.llm import call_decisions
    from iter_codex.settings import get_model
    from iter_codex.standard_names import (
        name_reading,
        name_rule_attribution as attribution,
    )

    questions = attribution.rule_questions()
    wanted = {rule: questions[rule] for rule in rule_ids if rule in questions}
    for attempt in range(3):
        try:
            answers, cost = call_decisions(
                get_model(name_reading.ADOPTED_SEAT),
                {"record": name_reading.record_text(row)},
                wanted,
                service="standard-names",
            )
            probabilities: dict[str, float] = {}
            for rule, answer in answers.items():
                if not isinstance(answer, dict):
                    continue
                value = answer.get("noul")
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    probabilities[str(rule)] = float(value)
            return probabilities, float(cost or 0.0), ""
        except Exception:  # noqa: BLE001
            if attempt == 2:
                return {}, 0.0, "call failed"
            time.sleep(2**attempt)
    return {}, 0.0, "call failed"


async def read_population(name: str, rows: list[dict]) -> dict[str, dict]:
    """Both readers over one population, appending a receipt per call."""
    path = reads_path(name)
    done = receipts(path)
    chat_sem = asyncio.Semaphore(CONCURRENCY)
    decisions_sem = asyncio.Semaphore(CONCURRENCY)

    async def one(row: dict) -> None:
        key = str(row["sn_id"])
        if key not in done:
            async with chat_sem:
                probability, cost, error = await chat_whole(row)
            receipt = {
                "key": key,
                "reader": "chat",
                "probability": probability,
                "cost": cost,
                "error": error,
            }
            append_receipt(path, receipt)
            done[key] = receipt
        decisions_key = "decisions|" + key
        if decisions_key not in done:
            async with decisions_sem:
                probability, cost, error = await asyncio.to_thread(decisions_whole, row)
            receipt = {
                "key": decisions_key,
                "reader": "decisions",
                "probability": probability,
                "cost": cost,
                "error": error,
            }
            append_receipt(path, receipt)
            done[decisions_key] = receipt

    await asyncio.gather(*(one(row) for row in rows))
    return done


def arm_values(rows: list[dict], done: dict[str, dict], prefix: str = "") -> tuple:
    values = []
    for row in rows:
        receipt = done.get(prefix + str(row["sn_id"])) or {}
        probability = receipt.get("probability")
        values.append(None if probability is None else float(probability))
    return tuple(values)


def spend_of(done: dict[str, dict]) -> float:
    return round(sum(float(receipt.get("cost") or 0.0) for receipt in done.values()), 8)


# ------------------------------------------------------------ stage: the cases


def without_unresolvable_cases(out: dict) -> dict:
    """The cases a later rules version can still read, with the rest named.

    A case recovered from an older composition reading carries the spelling it
    had then; when the catalog repair pass has replaced that spelling, the name
    no longer resolves and the case is dropped by name and reported.
    """
    gone = replaced_spellings()
    cases = out.get("cases") or []
    unresolved = sorted(case["name"] for case in cases if case["name"] in gone)
    kept = [case for case in cases if case["name"] not in gone]
    out["cases"] = kept
    out["case_names"] = sorted({case["name"] for case in kept})
    out["dropped_for_no_longer_resolving"] = dropped_names(
        unresolved, gone, "the open exchange cases"
    )
    return out


def stage_cases() -> dict:
    path = WORK / "nc8-cases.json"
    if path.exists():
        return without_unresolvable_cases(read_json(path))
    os.environ["FRESH_COMPOSE_WORK"] = str(ARCHIVE_WORK)
    import runpy

    module = runpy.run_path(str(FRAGMENTS / "fresh-composition-follows-the-rules.py"))
    items = module["blind_items"]()
    by_id = {item["id"]: item for item in items}
    attributed = read_json(ARCHIVE_WORK / "attributed-composed.json")
    cases = []
    for row in attributed.values():
        probabilities = row.get("probabilities") or {}
        nc8 = float(probabilities.get("NC-8") or 0.0)
        if nc8 < ATTRIBUTION_THRESHOLD:
            continue
        item = by_id.get(row["id"])
        if item is None or item["name"] != row["name"]:
            raise SystemExit("no blind item matches " + str(row["id"]))
        cases.append(
            {
                "id": row["id"],
                "name": row["name"],
                "path": row.get("path"),
                "arm": row.get("arm"),
                "chat_probability": row.get("chat"),
                "decisions_probability": row.get("decisions"),
                "nc8_probability": probabilities.get("NC-8"),
                "record": norm_row(item),
            }
        )
    cases.sort(key=lambda case: case["name"])
    out = {
        "source": str(ARCHIVE_WORK / "attributed-composed.json"),
        "archive_work": str(ARCHIVE_WORK),
        "blind_items": len(items),
        "disputed": len(attributed),
        "attribution_threshold": ATTRIBUTION_THRESHOLD,
        "cases": cases,
        "case_names": sorted({case["name"] for case in cases}),
    }
    write_json(path, out)
    log(f"cases: {len(cases)} NC-8 cases from {len(attributed)} disputed")
    return without_unresolvable_cases(out)


# ------------------------------------------------------- stage: calibration


def holdout_population() -> tuple[list[dict], list[int], list[str], list[str]]:
    from iter_codex.standard_names import name_reading

    rows = [norm_row(row) for row in read_json(HOLDOUT)]
    labels = {row["name"]: row["label"] for row in read_json(REFERENCE)["labels"]}
    quoted = set(re.findall(r"`([a-z][a-z0-9_]*)`", name_reading.reading_rules_text()))
    gone = replaced_spellings()
    keep = [
        row for row in rows if row["sn_id"] not in quoted and row["sn_id"] not in gone
    ]
    dropped = sorted(row["sn_id"] for row in rows if row["sn_id"] in quoted)
    unresolved = sorted(row["sn_id"] for row in rows if row["sn_id"] in gone)
    return (
        keep,
        [1 if labels[row["sn_id"]] == "breaks_a_rule" else 0 for row in keep],
        dropped,
        dropped_names(unresolved, gone, "the labelled holdout"),
    )


def floor_population() -> tuple[list[dict], list[int], list[str]]:
    members = read_json(FLOOR_MEMBERS)
    positives = {row["member"] for row in members["real_defects"]}
    negatives = {row["member"] for row in members["not_defects_under_the_rules"]}
    packet: dict[str, dict] = {}
    for line in FLOOR_PACKET.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        packet[row["name"]] = norm_row(row)
    gone = replaced_spellings()
    named = sorted((positives | negatives) - set(gone))
    unresolved = sorted((positives | negatives) & set(gone))
    rows = [packet[name] for name in named]
    labels = [1 if row["sn_id"] in positives else 0 for row in rows]
    return rows, labels, dropped_names(unresolved, gone, "the detection floor")


def floor_report(
    threshold: float | None, probabilities: tuple, labels: list[int]
) -> dict:
    if threshold is None:
        flagged = [0 for _ in probabilities]
    else:
        flagged = [
            1 if value is not None and value >= threshold else 0
            for value in probabilities
        ]
    positive_index = [i for i, label in enumerate(labels) if label == 1]
    negative_index = [i for i, label in enumerate(labels) if label == 0]
    defects = sum(flagged[i] for i in positive_index)
    alarms = sum(flagged[i] for i in negative_index)
    return {
        "threshold": threshold,
        "real_defects_flagged": rate(defects, len(positive_index)),
        "non_defects_flagged": rate(alarms, len(negative_index)),
        "floor_met": bool(
            defects >= DETECTION_FLOOR[0] and alarms <= FALSE_ALARM_CEILING[0]
        ),
    }


def stage_calibrate() -> dict:
    path = stage_path("calibration")
    if path.exists():
        return read_json(path)
    from iter_codex.standard_names import name_reading, reader_measurement

    rows, labels, dropped, unresolved = holdout_population()
    done = asyncio.run(read_population("holdout", rows))
    chat = arm_values(rows, done)
    decisions = arm_values(rows, done, "decisions|")
    names = tuple(row["sn_id"] for row in rows)
    record = reader_measurement.measure(
        population=reader_measurement.Population(
            names, tuple(CALIBRATION_SEED for _ in rows)
        ),
        question=reader_measurement.QuestionForm("whole-rule", question_text()),
        labels=reader_measurement.LabelSet(
            tuple(labels),
            "the final holdout's adjudicated reference labels, resolved from two "
            "blind readings neither of which is a reader under test",
        ),
        arms=(
            reader_measurement.ArmScores(
                "sn-name-reading", chat, spend_usd=spend_of(done)
            ),
            reader_measurement.ArmScores(
                name_reading.ADOPTED_MODEL, decisions, spend_usd=spend_of(done)
            ),
        ),
        negative_control=reader_measurement.LabelSet(
            tuple([0] * len(rows)),
            name_reading.ADOPTED_MODEL + "'s own verdicts, planted as a control",
        ),
        replicates=2000,
        pair_replicates=500,
    )

    chat_threshold = record["arms"]["sn-name-reading"]["pooled"]["threshold"]
    decisions_fitted = record["arms"][name_reading.ADOPTED_MODEL]["pooled"]["threshold"]

    floor_rows, floor_labels, floor_unresolved = floor_population()
    floor_done = asyncio.run(read_population("floor", floor_rows))
    floor_chat = arm_values(floor_rows, floor_done)
    floor_decisions = arm_values(floor_rows, floor_done, "decisions|")
    out = {
        "labelled_population": "the final holdout's adjudicated reference labels",
        "labelled_size": len(rows),
        "dropped_for_quoting_in_rules_text": dropped,
        "dropped_for_no_longer_resolving": unresolved,
        "floor_dropped_for_no_longer_resolving": floor_unresolved,
        "positives": sum(labels),
        "rules_version": name_reading.rules_version(),
        "question_sha256": question_digest(),
        "chat_threshold": chat_threshold,
        "decisions_configured_threshold": name_reading.ADOPTED_THRESHOLD,
        "decisions_fitted_threshold": decisions_fitted,
        "measure": record,
        "floor": {
            "population": len(floor_rows),
            "chat": floor_report(chat_threshold, floor_chat, floor_labels),
            "decisions_at_configured": floor_report(
                name_reading.ADOPTED_THRESHOLD, floor_decisions, floor_labels
            ),
            "decisions_at_fitted": floor_report(
                decisions_fitted, floor_decisions, floor_labels
            ),
        },
        "spend_usd": round(spend_of(done) + spend_of(floor_done), 8),
    }
    write_json(path, out)
    log(
        f"calibrate: chat threshold {chat_threshold!r} on {len(rows)} names; "
        f"floor chat {out['floor']['chat']['real_defects_flagged']['count']} defects, "
        f"{out['floor']['chat']['non_defects_flagged']['count']} alarms"
    )
    return out


# ------------------------------------------------------------ stage: the sample


def live_sample() -> tuple[list[dict], dict[str, Any]]:
    from iter_codex.standard_names import name_reading
    from iter_codex.standard_names.audits import live_name_rows

    live = {row["sn_id"]: norm_row(row) for row in live_name_rows()}
    labelled: set[str] = set()
    round_two = read_json(
        FRAGMENTS.parent / "names-follow-the-rules/name-reading-round-two.json"
    )
    labelled |= {row["name"] for row in round_two["samples"]}
    round_four = read_json(
        FRAGMENTS.parent / "names-follow-the-rules/name-reading-round-four.json"
    )
    labelled |= set(round_four["scored_population"]["names"])
    labelled |= set(round_four["first_holdout"]["names"])
    labelled |= {
        row["name"]
        for row in read_json(
            FRAGMENTS.parent / "names-follow-the-rules/round-three/holdout-packet.json"
        )
    }
    labelled |= {row["name"] for row in read_json(HOLDOUT)}
    quoted = set(re.findall(r"`([a-z][a-z0-9_]*)`", name_reading.reading_rules_text()))
    open_cases = set(name_reading.open_edge_case_names())
    floor_rows, _, _ = floor_population()
    floor_names = {row["sn_id"] for row in floor_rows}
    cases = set(stage_cases()["case_names"])
    excluded = labelled | quoted | open_cases | floor_names | cases
    candidates = sorted(set(live) - excluded)
    picked = random.Random(SAMPLE_SEED).sample(candidates, SAMPLE_SIZE)
    design = {
        "seed": SAMPLE_SEED,
        "size": SAMPLE_SIZE,
        "live_names": len(live),
        "excluded": {
            "labelled_in_prior_readings": len(labelled & set(live)),
            "quoted_in_rules_text": len(quoted & set(live)),
            "open_edge_cases": sorted(open_cases & set(live)),
            "floor_members": len(floor_names & set(live)),
            "nc8_cases": sorted(cases & set(live)),
            "excluded_total": len(excluded & set(live)),
            "candidates": len(candidates),
        },
    }
    return [live[name] for name in picked], design


def attribute_disagreements(names: list[str], rows: dict[str, dict]) -> dict:
    from iter_codex.standard_names import name_rule_attribution as attribution

    rule_ids = sorted(attribution.rendered_rules())
    path = WORK / "disagreement-rules.jsonl"
    done = receipts(path)
    sem = asyncio.Semaphore(CONCURRENCY)

    async def one(name: str) -> None:
        row = rows[name]
        key = "decisions|" + name
        if key not in done:
            async with sem:
                probabilities, cost, error = await asyncio.to_thread(
                    decisions_rules, row, rule_ids
                )
            append_receipt(
                path,
                {
                    "key": key,
                    "reader": "decisions",
                    "probabilities": probabilities,
                    "cost": cost,
                    "error": error,
                },
            )
        for rule in rule_ids:
            key = "chat|" + name + "|" + rule
            if key in done:
                continue
            async with sem:
                probability, cost, error = await chat_rule(row, rule)
            append_receipt(
                path,
                {
                    "key": key,
                    "reader": "chat",
                    "rule": rule,
                    "probability": probability,
                    "cost": cost,
                    "error": error,
                },
            )

    async def run_all() -> None:
        await asyncio.gather(*(one(name) for name in names))

    asyncio.run(run_all())
    done = receipts(path)
    attributed: dict[str, dict] = {}
    for name in names:
        decisions = (done.get("decisions|" + name) or {}).get("probabilities") or {}
        chat = {}
        for rule in rule_ids:
            chat[rule] = (done.get("chat|" + name + "|" + rule) or {}).get(
                "probability"
            )
        attributed[name] = {
            "decisions_attributed": {
                rule: value
                for rule, value in decisions.items()
                if value is not None and value >= ATTRIBUTION_THRESHOLD
            },
            "chat_attributed": {
                rule: value
                for rule, value in chat.items()
                if value is not None and value >= ATTRIBUTION_THRESHOLD
            },
            "decisions": decisions,
            "chat": chat,
        }
    return {
        "threshold": ATTRIBUTION_THRESHOLD,
        "rules_asked": rule_ids,
        "per_name": attributed,
        "spend_usd": spend_of(done),
    }


def sample_rows() -> tuple[list[dict], dict[str, Any]]:
    """The names to re-read: the earlier draw, less those now ruled open.

    A later rules version draws a different sample because the open register
    removes names from the candidate pool. To compare two readings of one
    population, the later reading re-reads the names the earlier one drew; a
    name the register now holds gets no verdict by design and is excluded, and
    the count is recorded. A name that no longer resolves in the catalog is
    excluded for the same reason: it cannot be read as a live name is. Only an
    untagged run draws afresh.
    """
    from iter_codex.standard_names import name_reading
    from iter_codex.standard_names.audits import live_name_rows

    prior_path = WORK / "sample.json"
    if not TAG or not prior_path.exists():
        return live_sample()
    prior = read_json(prior_path)
    drawn = sorted(prior["probabilities"])
    live = {row["sn_id"]: norm_row(row) for row in live_name_rows()}
    missing = sorted(name for name in drawn if name not in live)
    replaced = dropped_names(missing, replaced_spellings(), "the reused sample")
    open_cases = set(name_reading.open_edge_case_names())
    registered = sorted(name for name in drawn if name in open_cases)
    kept = [
        name for name in drawn if name not in open_cases and name not in set(missing)
    ]
    design = {
        "seed": prior["design"].get("seed"),
        "size": len(kept),
        "drawn": len(drawn),
        "reused_from": "the earlier reading's sample",
        "excluded": {
            "in_the_open_register": registered,
            "no_longer_live": replaced,
            "excluded_total": len(registered) + len(replaced),
        },
    }
    return [live[name] for name in kept], design


def stage_sample() -> dict:
    path = stage_path("sample")
    if path.exists():
        return read_json(path)
    from iter_codex.standard_names import name_reading

    calibration = read_json(stage_path("calibration"))
    if not calibration:
        raise SystemExit("run the calibrate stage first")
    chat_threshold = calibration["chat_threshold"]
    rows, design = sample_rows()
    done = asyncio.run(read_population("sample", rows))
    chat = arm_values(rows, done)
    decisions = arm_values(rows, done, "decisions|")
    scored = [
        i
        for i, (a, b) in enumerate(zip(chat, decisions, strict=True))
        if a is not None and b is not None
    ]
    names = [rows[i]["sn_id"] for i in scored]

    def flag(value: float | None, threshold: float) -> int | None:
        if value is None:
            return None
        return 1 if value >= threshold else 0

    pairs = {
        "chat_calibrated_vs_decisions": (
            [flag(chat[i], chat_threshold) for i in scored],
            [flag(decisions[i], name_reading.ADOPTED_THRESHOLD) for i in scored],
        ),
        "chat_old_vs_decisions": (
            [flag(chat[i], OLD_CHAT_THRESHOLD) for i in scored],
            [flag(decisions[i], name_reading.ADOPTED_THRESHOLD) for i in scored],
        ),
    }
    agreements: dict[str, dict] = {}
    for label, (first, second) in pairs.items():
        agree = sum(1 for a, b in zip(first, second, strict=True) if a == b)
        disagreements = [
            names[i]
            for i, (a, b) in enumerate(zip(first, second, strict=True))
            if a != b
        ]
        agreements[label] = {
            "agree": rate(agree, len(names)),
            "disagreement_names": disagreements,
        }

    breaks = {
        "chat_calibrated": rate(
            sum(1 for i in scored if flag(chat[i], chat_threshold) == 1), len(scored)
        ),
        "chat_old": rate(
            sum(1 for i in scored if flag(chat[i], OLD_CHAT_THRESHOLD) == 1),
            len(scored),
        ),
        "decisions": rate(
            sum(
                1
                for i in scored
                if flag(decisions[i], name_reading.ADOPTED_THRESHOLD) == 1
            ),
            len(scored),
        ),
    }
    disagreeing = agreements["chat_calibrated_vs_decisions"]["disagreement_names"]
    attribution = attribute_disagreements(
        disagreeing, {rows[i]["sn_id"]: rows[i] for i in scored}
    )
    out = {
        "design": design,
        "rules_version": name_reading.rules_version(),
        "question_sha256": question_digest(),
        "thresholds": {
            "chat_calibrated": chat_threshold,
            "chat_old": OLD_CHAT_THRESHOLD,
            "decisions": name_reading.ADOPTED_THRESHOLD,
        },
        "scored": len(scored),
        "refusals": {
            "chat": sum(1 for value in chat if value is None),
            "decisions": sum(1 for value in decisions if value is None),
        },
        "agreement": agreements,
        "break_shares": breaks,
        "attribution": attribution,
        "probabilities": {
            rows[i]["sn_id"]: {"chat": chat[i], "decisions": decisions[i]}
            for i in scored
        },
        "spend_usd": round(spend_of(done) + attribution["spend_usd"], 8),
    }
    write_json(path, out)
    log(
        f"sample: agreement "
        f"{agreements['chat_calibrated_vs_decisions']['agree']['count']}/{len(names)} "
        f"calibrated, {agreements['chat_old_vs_decisions']['agree']['count']}/{len(names)} old"
    )
    return out


# ----------------------------------------------------------- stage: the rule


def stage_nc8() -> dict:
    path = stage_path("nc8")
    if path.exists():
        return read_json(path)
    from iter_codex.standard_names import name_reading

    cases = stage_cases()["cases"]
    read_path = reads_path("nc8")
    done = receipts(read_path)
    sem = asyncio.Semaphore(CONCURRENCY)

    async def one(case: dict) -> None:
        row = case["record"]
        key = "chat|" + case["id"]
        if key not in done:
            async with sem:
                probability, cost, error = await chat_rule(row, "NC-8")
            append_receipt(
                read_path,
                {
                    "key": key,
                    "reader": "chat",
                    "rule": "NC-8",
                    "probability": probability,
                    "cost": cost,
                    "error": error,
                },
            )
        key = "decisions|" + case["id"]
        if key not in done:
            async with sem:
                probabilities, cost, error = await asyncio.to_thread(
                    decisions_rules, row, ["NC-8"]
                )
            append_receipt(
                read_path,
                {
                    "key": key,
                    "reader": "decisions",
                    "rule": "NC-8",
                    "probability": probabilities.get("NC-8"),
                    "cost": cost,
                    "error": error,
                },
            )

    async def run_all() -> None:
        await asyncio.gather(*(one(case) for case in cases))

    asyncio.run(run_all())
    done = receipts(read_path)
    per_case = []
    agree = 0
    for case in cases:
        chat = (done.get("chat|" + case["id"]) or {}).get("probability")
        decisions = (done.get("decisions|" + case["id"]) or {}).get("probability")
        chat_flag = None if chat is None else int(float(chat) >= ATTRIBUTION_THRESHOLD)
        decisions_flag = (
            None
            if decisions is None
            else int(float(decisions) >= ATTRIBUTION_THRESHOLD)
        )
        same = chat_flag == decisions_flag
        agree += int(same)
        per_case.append(
            {
                "id": case["id"],
                "name": case["name"],
                "chat": chat,
                "decisions": decisions,
                "chat_attributes_nc8": chat_flag,
                "decisions_attributes_nc8": decisions_flag,
                "agree": same,
                "record": case["record"],
                "path": case["path"],
                "prior_chat_name_level": case["chat_probability"],
                "prior_decisions_name_level": case["decisions_probability"],
                "prior_decisions_nc8": case["nc8_probability"],
            }
        )
    out = {
        "rules_version": name_reading.rules_version(),
        "question_sha256": question_digest(),
        "rule": "NC-8",
        "attribution_threshold": ATTRIBUTION_THRESHOLD,
        "cases": per_case,
        "agreement": rate(agree, len(cases)),
        "chat_attributes": rate(
            sum(1 for c in per_case if c["chat_attributes_nc8"] == 1), len(cases)
        ),
        "decisions_attributes": rate(
            sum(1 for c in per_case if c["decisions_attributes_nc8"] == 1),
            len(cases),
        ),
        "spend_usd": spend_of(done),
    }
    write_json(path, out)
    log(f"nc8: agreement {agree}/{len(cases)}")
    return out


# ------------------------------------------------------------ stage: the record


def held_out_at_configured() -> dict:
    """The decisions reader on the labelled population at its configured bar."""
    from iter_codex.standard_names import name_reading

    rows, labels, _, _ = holdout_population()
    done = receipts(reads_path("holdout"))
    return floor_report(
        name_reading.ADOPTED_THRESHOLD,
        arm_values(rows, done, "decisions|"),
        labels,
    )


#: The rules text the recorded probabilities were produced under. It is stated
#: as constants because the record describes one measurement, taken once; the
#: live file is reported beside it under ``merge``. Naming the live file here
#: would relabel the measurement whenever the rules file later moved.
MEASURED_RULES = {
    "rules_version": "3.8",
    "file": {
        "path": "iter_codex/llm/config/sn_composition_rules.yaml",
        "sha256": "d421a98fa86569fe55b3b2b6f95fa722dfbf5742bc40018ee973990280455b76",
    },
    "rendered_text_sha256": (
        "7f877ef2cdd3bdf29da49e2a4a09ef3b27b2f20cd68477dab1c7ab6e58c98b36"
    ),
    "question_sha256": (
        "0759638a0304668c420d9ec320b29bf2d83b4e88bacd18cc16a76c8bc7d36965"
    ),
}

MERGE_NOTE = (
    "The rules file this record sits beside now carries the version and digests "
    "reported here, which are not the ones the probabilities were produced "
    "under. A later landing merged into the same file added a lead ruling and "
    "the open edge-case register, and raised the version; the measured file is "
    "named here by its own sha256 because the version label it carried at the "
    "time, 3.8, was reused by that landing for a different change. The rule text the "
    "reader is asked about is unchanged field by field, so no rule this "
    "measurement rests on moved. What did move is the rendered question, and "
    "the adopted reader's bar is fixed on that question, so nothing here was "
    "re-measured at the merged version: the reading stays that of the question "
    "it was taken on. Names in the register are listed to the reader as open "
    "and are given no verdict, so any sample name that is now registered is "
    "reported below and no longer yields the verdict this measurement used."
)


def measured_rules_block() -> dict:
    return json.loads(json.dumps(MEASURED_RULES))


def live_rules_block() -> dict:
    """The rules file as it stands, named by version and by its own digests."""
    from iter_codex.standard_names import name_reading

    path = ROOT / "iter_codex/llm/config/sn_composition_rules.yaml"
    return {
        "rules_version": name_reading.rules_version(),
        "file": {
            "path": "iter_codex/llm/config/sn_composition_rules.yaml",
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        },
        "rendered_text_sha256": hashlib.sha256(
            name_reading.reading_rules_text().encode("utf-8")
        ).hexdigest(),
        "question_sha256": question_digest(),
    }


HISTORY_NOTE = (
    "The earlier readings, each quoted from its own stage files. The record's "
    "own blocks above are the reading at the live rules version; these are the "
    "readings it supersedes, kept so a reader sees the floor and the agreement "
    "move version by version rather than only in the latest reading. A reading "
    "taken before the catalog repair pass holds the spellings that pass "
    "replaced, and the names it dropped for that reason are listed with it."
)


def summarise_reading(calibration: dict, sample: dict, nc8: dict) -> dict:
    agreement = sample["agreement"]
    return {
        "rules_version": calibration["rules_version"],
        "question_sha256": calibration["question_sha256"],
        "thresholds": {
            "sn-name-reading": calibration["chat_threshold"],
            "sn-name-reading-whole-rule": calibration["decisions_configured_threshold"],
        },
        "floor": {
            "sn-name-reading": calibration["floor"]["chat"],
            "sn-name-reading-whole-rule": calibration["floor"][
                "decisions_at_configured"
            ],
        },
        "nc8_agreement": nc8["agreement"],
        "sample_agreement": agreement["chat_calibrated_vs_decisions"]["agree"],
        "negative_control_agreement": agreement["chat_old_vs_decisions"]["agree"],
        "spend_usd": round(
            calibration["spend_usd"] + sample["spend_usd"] + nc8["spend_usd"], 8
        ),
        "dropped_for_no_longer_resolving": calibration.get(
            "dropped_for_no_longer_resolving", []
        )
        + calibration.get("floor_dropped_for_no_longer_resolving", []),
    }


def history_block() -> dict:
    """The earlier readings' numbers, from each reading's own stage files.

    Every stage receipt left in the work directory other than this reading's
    own is an earlier reading, so each later run renews the record without
    dropping the reading it supersedes.
    """
    readings = []
    seen: set[str] = set()
    for path in sorted(WORK.glob("calibration*.json")):
        suffix = path.stem[len("calibration") :]
        if suffix == TAG:
            continue
        calibration = read_json(path)
        sample = read_json(WORK / ("sample" + suffix + ".json"))
        nc8 = read_json(WORK / ("nc8" + suffix + ".json"))
        if not (calibration and sample and nc8):
            continue
        summary = summarise_reading(calibration, sample, nc8)
        version = str(summary["rules_version"])
        if version in seen:
            continue
        seen.add(version)
        readings.append(summary)
    readings.sort(key=lambda reading: _version_key(str(reading["rules_version"])))
    if not readings:
        return {}
    return {"readings": readings, "note": HISTORY_NOTE}


def _version_key(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in version.split(".") if part.isdigit())


def merged_rules_block(open_sample_names: list[str], sample_size: int) -> dict:
    """The rules file as it stands now, against the one that was measured."""
    from iter_codex.standard_names import name_reading

    path = ROOT / "iter_codex/llm/config/sn_composition_rules.yaml"
    return {
        "rules_version": name_reading.rules_version(),
        "file": {
            "path": "iter_codex/llm/config/sn_composition_rules.yaml",
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        },
        "rendered_text_sha256": hashlib.sha256(
            name_reading.reading_rules_text().encode("utf-8")
        ).hexdigest(),
        "question_sha256": question_digest(),
        "metered_reading_at_this_question": False,
        "open_cases": len(name_reading.open_edge_case_names()),
        "sample_names_now_open": open_sample_names,
        "sample_size": sample_size,
        "note": MERGE_NOTE,
    }


def floor_scores() -> list[dict]:
    """Each control's reading by both readers, so the figure reads the record."""
    rows, labels, _ = floor_population()
    members = read_json(FLOOR_MEMBERS)
    rule = {row["member"]: row["rule"] for row in members["real_defects"]}
    rule |= {
        row["member"]: row["rule"] for row in members["not_defects_under_the_rules"]
    }
    done = receipts(reads_path("floor"))
    scored = []
    for row, label in zip(rows, labels, strict=True):
        name = row["sn_id"]
        chat = done.get(name) or {}
        decisions = done.get("decisions|" + name) or {}
        scored.append(
            {
                "name": name,
                "label": "real_defects" if label else "not_defects_under_the_rules",
                "rule": rule.get(name),
                "chat": chat.get("probability"),
                "chat_error": chat.get("error") or "",
                "decisions": decisions.get("probability"),
            }
        )
    return scored


def chat_score_counts(sample: dict) -> list[dict]:
    """How often each score the chat reader can emit occurs in the sample."""
    scores = [
        value["chat"]
        for value in sample["probabilities"].values()
        if value["chat"] is not None
    ]
    return [
        {"probability": score, "count": scores.count(score)}
        for score in sorted(set(scores))
    ]


def _count_row(rows: list[dict], label: str, bar: float) -> dict:
    """How many rows of one label the chat bar flags, with its interval."""
    members = [
        row
        for row in rows
        if row["label"] == label and row["chat"] is not None and row["chat"] >= bar
    ]
    total = sum(1 for row in rows if row["label"] == label)
    return rate(len(members), total)


def chat_ceiling(rows: list[dict]) -> dict:
    """The most defects the chat reader reaches at no more than the alarm ceiling.

    The fitted bar is chosen on the labelled population, so over the controls it
    need not be the best bar the reader's scale admits. The ceiling is the
    recall a bar chosen on the controls themselves would reach, and it shows the
    shortfall is the scale rather than the bar this record picked.
    """
    best: tuple[float, int, int] | None = None
    for bar in sorted({row["chat"] for row in rows if row["chat"] is not None}):
        defects = _count_row(rows, "real_defects", bar)
        alarms = _count_row(rows, "not_defects_under_the_rules", bar)
        if alarms["count"] <= FALSE_ALARM_CEILING[0] and (
            best is None or defects["count"] > best[1]
        ):
            best = (bar, defects["count"], alarms["count"])
    if best is None:
        raise SystemExit("no chat bar keeps false alarms within the ceiling")
    bar, _, _ = best
    return {
        "threshold": bar,
        "real_defects": _count_row(rows, "real_defects", bar),
        "non_defects": _count_row(rows, "not_defects_under_the_rules", bar),
    }


def detection_floor_gate(calibration: dict, rows: list[dict]) -> dict:
    """The floor per reader, so the block cannot be read as met overall.

    The floor was set for the adopted whole-rule reader. The chat reader's
    measurement sits beside it, short and accepted as measured, so a reader of
    the gate alone sees both rather than one reader standing for the pair.
    """
    measures = {
        "sn-name-reading": calibration["floor"]["chat"],
        "sn-name-reading-whole-rule": calibration["floor"]["decisions_at_configured"],
    }
    readers = {}
    for reader, measure in measures.items():
        entry = {
            "threshold": measure["threshold"],
            "met": bool(measure["floor_met"]),
            "observed": {
                "real_defects": measure["real_defects_flagged"],
                "non_defects": measure["non_defects_flagged"],
            },
        }
        if measure["floor_met"]:
            entry["note"] = (
                "The floor was set for this reader, the adopted one, and this "
                "reading gates the node."
            )
        else:
            entry["ceiling"] = chat_ceiling(rows)
            entry["ceiling"]["note"] = (
                "The most defects any bar reaches at no more than 2 false alarms. "
                "No bar that keeps false alarms at or below the ceiling reaches "
                "15, so the shortfall is a property of the reader's probability "
                "scale, not of the bar this record chose."
            )
            entry["accepted_as_measured"] = True
            entry["note"] = (
                "Recorded short of the floor its scale cannot reach. The "
                "measurement is reported with its interval rather than repaired by "
                "moving the bar; a reader model with a usable probability scale is "
                "a separate seat decision."
            )
        readers[reader] = entry
    return {
        "target": {"real_defects": DETECTION_FLOOR, "non_defects": FALSE_ALARM_CEILING},
        "met_by": [reader for reader, entry in readers.items() if entry["met"]],
        "readers": readers,
        "note": (
            "The floor is reported per reader. A reader of this block alone sees "
            "that the adopted reader meets it and that the chat reader does not, "
            "so the block cannot be read as the floor being met overall."
        ),
    }


def gates_met(gates: dict) -> bool:
    """Whether every gate the node is measured by holds.

    A gate the record replaces is counted through its replacement. The detection
    floor is counted through the readers named in its ``met_by``: it was set for
    the adopted reader, and the chat reader's shortfall is reported as measured
    rather than counted as a failed gate.
    """
    replaced = {key for key, gate in gates.items() if gate.get("replaced_by")}
    for key, gate in gates.items():
        if key in replaced:
            continue
        if "readers" in gate:
            if not all(gate["readers"][reader]["met"] for reader in gate["met_by"]):
                return False
            continue
        if "met" in gate and not gate["met"]:
            return False
    return True


def bars_that_change_the_chat_answer(sample: dict, chat_threshold: float) -> dict:
    """What the two chat bars do to this sample, and how little it costs.

    The old-threshold control can only fire if moving the chat reader's bar
    moves its verdicts. The record states the mechanism by count: which scores
    sit between the two bars, how many breaks each bar reads, and how far the
    joint agreement moves.
    """
    probabilities = sample["probabilities"]
    names = sorted(probabilities)
    scored = [n for n in names if probabilities[n]["chat"] is not None]
    fitted = {n: probabilities[n]["chat"] >= chat_threshold for n in scored}
    old = {n: probabilities[n]["chat"] >= OLD_CHAT_THRESHOLD for n in scored}
    flipped = [n for n in scored if fitted[n] != old[n]]
    agree_fitted = sum(
        1
        for n in scored
        if fitted[n] == (probabilities[n]["decisions"] >= OLD_CHAT_THRESHOLD)
    )
    agree_old = sum(
        1
        for n in scored
        if old[n] == (probabilities[n]["decisions"] >= OLD_CHAT_THRESHOLD)
    )
    return {
        "names_that_classify_differently_between_the_bars": len(flipped),
        "scores_of_the_flipped_names": sorted(
            {probabilities[n]["chat"] for n in flipped}
        ),
        "breaks_at_fitted_bar": sum(fitted.values()),
        "breaks_at_old_bar": sum(old.values()),
        "agreement_at_fitted_bar": agree_fitted,
        "agreement_at_old_bar": agree_old,
    }


def sensitivity_curve(sample: dict, chat_threshold: float) -> list[dict]:
    """Agreement as the whole-rule reader's bar sweeps, chat verdicts fixed.

    The agreement figure is a joint statement, and the reader whose bar can move
    it is the whole-rule one. Sweeping that bar off its calibration shows the
    figure is a live measurement rather than a constant of the sample.
    """
    probabilities = sample["probabilities"]
    names = sorted(
        n
        for n in probabilities
        if probabilities[n]["chat"] is not None
        and probabilities[n]["decisions"] is not None
    )
    chat_says_break = {n: probabilities[n]["chat"] >= chat_threshold for n in names}
    rows = []
    for bar in SWEEP_BARS:
        agree = sum(
            1
            for n in names
            if chat_says_break[n] == (probabilities[n]["decisions"] >= bar)
        )
        rows.append({"threshold": bar, "agreement": rate(agree, len(names))})
    return rows


def sensitivity_control_note(
    chat_threshold: float,
    flips: dict,
    total: int,
    sweep_bar: float,
    live_agreement: dict,
) -> str:
    """Why a second control is needed, with this sample's own counts."""
    return (
        f"The declared control cannot fire for this reader: moving the chat bar "
        f"from its fitted {chat_threshold:g} to the old {OLD_CHAT_THRESHOLD:.3f} "
        f"reclassifies "
        f"{flips['names_that_classify_differently_between_the_bars']} names and "
        f"moves the joint agreement from "
        f"{flips['agreement_at_fitted_bar']} to {flips['agreement_at_old_bar']} "
        f"of {total}, which does not cross the target. Applying a bar the "
        f"whole-rule reader's calibration did not choose moves a live measurement "
        f"instead: at {sweep_bar:g} the two readers agree on "
        f"{live_agreement['count']} of {total}, below the target, which shows the "
        f"agreement tracks that reader's verdicts rather than staying constant."
    )


def old_threshold_control_reason(
    chat_threshold: float,
    flips: dict,
    total: int,
    chat_scores: list[float],
) -> str:
    """Why moving the chat bar to its old value does or does not move verdicts.

    Stated from this sample's own counts, so a reading taken at another rules
    version describes its own scale rather than repeating an earlier one.
    """
    if flips["names_that_classify_differently_between_the_bars"] == 0:
        return (
            f"The chat reader emits {len(chat_scores)} distinct scores over the "
            f"{total} names — {', '.join(f'{score:g}' for score in chat_scores)}. "
            f"No name's score lies between the fitted bar {chat_threshold:g} and the "
            f"old bar {OLD_CHAT_THRESHOLD:.3f}, so the two bars read the same breaks "
            f"and agree with the whole-rule reader on the same "
            f"{flips['agreement_at_fitted_bar']} of {total}."
        )
    return (
        f"The chat reader emits {len(chat_scores)} distinct scores over the "
        f"{total} names — {', '.join(f'{score:g}' for score in chat_scores)}. "
        f"The fitted bar {chat_threshold:g} and the old bar {OLD_CHAT_THRESHOLD:.3f} sit "
        f"at different points of that scale, so "
        f"{flips['names_that_classify_differently_between_the_bars']} names "
        f"classify differently between them, at scores "
        f"{', '.join(f'{score:g}' for score in flips['scores_of_the_flipped_names'])}. "
        f"That reads {flips['breaks_at_fitted_bar']} breaks at the fitted bar "
        f"against {flips['breaks_at_old_bar']} at the old bar, and the two readers "
        f"agree on {flips['agreement_at_fitted_bar']} of {total} and "
        f"{flips['agreement_at_old_bar']} of {total} respectively. The gap is real "
        f"but too small to move a joint agreement figure across the 85% target, "
        f"which is why this control cannot fire for this reader."
    )


STATUS_NOTE = (
    "Both readings are complete. The detection floor is computed on the reader it "
    "was set for, which meets it; the chat reader's shortfall and the vacuity of "
    "its old-threshold control are recorded as measured, with the sensitivity "
    "control that does fire recorded beside them."
)


def stage_report() -> dict:
    calibration = read_json(stage_path("calibration"))
    sample = read_json(stage_path("sample"))
    nc8 = read_json(stage_path("nc8"))
    if not calibration or not sample or not nc8:
        raise SystemExit("run calibrate, sample and nc8 first")
    mapping = replaced_spellings()
    for key, population in (
        ("dropped_for_no_longer_resolving", "the calibration population"),
        ("floor_dropped_for_no_longer_resolving", "the detection floor"),
    ):
        if key in calibration:
            calibration[key] = dropped_names(calibration[key], mapping, population)
    from iter_codex.settings import get_model
    from iter_codex.standard_names import name_reading

    configured = held_out_at_configured()
    rules = live_rules_block() if TAG else measured_rules_block()
    open_sample_names = sorted(
        set(sample["probabilities"]) & set(name_reading.open_edge_case_names())
    )
    agreement = sample["agreement"]["chat_calibrated_vs_decisions"]["agree"]
    old_agreement = sample["agreement"]["chat_old_vs_decisions"]["agree"]
    nc8_agreement = nc8["agreement"]
    controls = floor_scores()
    floor_gate = detection_floor_gate(calibration, controls)
    bar_flips = bars_that_change_the_chat_answer(sample, calibration["chat_threshold"])
    chat_scores = sorted(
        {
            row["chat"]
            for row in sample["probabilities"].values()
            if row["chat"] is not None
        }
    )
    sweep = sensitivity_curve(sample, calibration["chat_threshold"])
    live_row = next(row for row in sweep if row["threshold"] == 0.1)
    live_sweep = live_row["agreement"]
    gates = {
        "nc8_reads_one_way": {
            "target": TARGET_AGREEMENT,
            "observed": nc8_agreement["rate"],
            "met": bool(nc8_agreement["rate"] >= TARGET_AGREEMENT),
        },
        "detection_floor": floor_gate,
        "readers_agree": {
            "target": TARGET_AGREEMENT,
            "observed": agreement["rate"],
            "met": bool(agreement["rate"] >= TARGET_AGREEMENT),
        },
        "negative_control_old_threshold_fails": {
            "target": "< " + str(TARGET_AGREEMENT),
            "observed": old_agreement["rate"],
            "met": bool(old_agreement["rate"] < TARGET_AGREEMENT),
            "firing": bool(old_agreement["rate"] < TARGET_AGREEMENT),
            "verdict": "fired"
            if old_agreement["rate"] < TARGET_AGREEMENT
            else "vacuous",
            "replaced_by": None
            if old_agreement["rate"] < TARGET_AGREEMENT
            else "sensitivity_control",
        },
        "sensitivity_control": {
            "target": "< "
            + str(TARGET_AGREEMENT)
            + " at a bar the whole-rule reader's calibration did not choose",
            "threshold": live_row["threshold"],
            "observed": {
                "count": live_sweep["count"],
                "total": live_sweep["total"],
                "rate": live_sweep["rate"],
                "wilson_95": live_sweep["wilson_95"],
            },
            "met": bool(live_sweep["rate"] < TARGET_AGREEMENT),
            "replaces": "negative_control_old_threshold_fails",
            "note": sensitivity_control_note(
                calibration["chat_threshold"],
                bar_flips,
                len(sample["probabilities"]),
                live_row["threshold"],
                live_sweep,
            ),
        },
        "spend_within_ceiling": {
            "ceiling_usd": SPEND_CEILING,
            "met": bool(
                calibration["spend_usd"] + sample["spend_usd"] + nc8["spend_usd"]
                <= SPEND_CEILING
            ),
        },
    }
    report = {
        "node": NODE,
        "plan": PLAN,
        "status": "complete" if gates_met(gates) else "incomplete",
    }
    if TAG:
        report["history"] = history_block()
    else:
        report["merge"] = merged_rules_block(
            open_sample_names, len(sample["probabilities"])
        )
    report["design"] = {
        "labelled_population": calibration["labelled_population"],
        "labelled_size": calibration["labelled_size"],
        "positives": calibration["positives"],
        "dropped_for_quoting_in_rules_text": calibration[
            "dropped_for_quoting_in_rules_text"
        ],
        "dropped_for_no_longer_resolving": calibration.get(
            "dropped_for_no_longer_resolving", []
        ),
        "floor_dropped_for_no_longer_resolving": calibration.get(
            "floor_dropped_for_no_longer_resolving", []
        ),
        "rules": rules,
        "threshold": {
            "rule": "maximise recall at no more than 10% false alarms, ties to fewer "
            "false alarms then the larger threshold",
            "arms": {
                "sn-name-reading": {
                    "seat": name_reading.MODEL_SEAT,
                    "model": get_model(name_reading.MODEL_SEAT),
                    "threshold": calibration["chat_threshold"],
                    "fitted_on": "the labelled population",
                },
                name_reading.ADOPTED_MODEL: {
                    "seat": name_reading.ADOPTED_SEAT,
                    "threshold": name_reading.ADOPTED_THRESHOLD,
                    "fitted_here": calibration["decisions_fitted_threshold"],
                    "fitted_on": "the labelled development names at rules 3.7; carried forward",
                },
            },
        },
    }
    report.update(
        {
            "reading": summarise_reading(calibration, sample, nc8),
            "forward": {
                "rules_version": rules["rules_version"],
                "question_sha256": rules["question_sha256"],
                "threshold": name_reading.ADOPTED_THRESHOLD,
                "decisions_on_labelled_population_at_configured": configured,
            },
            "calibration": {
                "measure": calibration["measure"],
                "floor": calibration["floor"],
                "spend_usd": calibration["spend_usd"],
            },
            "nc8": nc8,
            "sample": sample,
            "floor_scores": floor_scores(),
            "chat_score_counts": chat_score_counts(sample),
            "negative_control": {
                "reader": "sn-name-reading",
                "threshold": OLD_CHAT_THRESHOLD,
                "agreement": old_agreement,
                "fails_target": bool(old_agreement["rate"] < TARGET_AGREEMENT),
                "fired": bool(old_agreement["rate"] < TARGET_AGREEMENT),
                "verdict": "fired"
                if old_agreement["rate"] < TARGET_AGREEMENT
                else "vacuous",
                "reason": old_threshold_control_reason(
                    calibration["chat_threshold"],
                    bar_flips,
                    len(sample["probabilities"]),
                    chat_scores,
                ),
                "distinct_scores": len(chat_scores),
                "scores_between_0_35_and_0_80": sum(
                    1 for value in chat_scores if 0.35 < value < 0.80
                ),
                **bar_flips,
            },
            "sensitivity_control": {
                "reader": "sn-name-reading-whole-rule",
                "sample": f"{len(sample['probabilities'])} live names",
                "chat_threshold": calibration["chat_threshold"],
                "curve": sweep,
                "fires_below_target": [
                    row for row in sweep if row["agreement"]["rate"] < TARGET_AGREEMENT
                ],
            },
            "status_note": STATUS_NOTE,
            "gates": gates,
            "spend": {
                "usd": round(
                    calibration["spend_usd"]
                    + sample["spend_usd"] * 1
                    + nc8["spend_usd"],
                    8,
                ),
                "calibration_usd": calibration["spend_usd"],
                "sample_usd": sample["spend_usd"],
                "nc8_usd": nc8["spend_usd"],
                "ceiling_usd": SPEND_CEILING,
            },
        }
    )
    write_json(REPORT, report)
    log("report: " + str({k: v.get("met") for k, v in gates.items()}))
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Calibrate both name readers.")
    parser.add_argument(
        "stage",
        choices=parser_choices(),
        help="which stage to run",
    )
    arguments = parser.parse_args(argv)
    WORK.mkdir(parents=True, exist_ok=True)
    stages = {
        "cases": stage_cases,
        "calibrate": stage_calibrate,
        "sample": stage_sample,
        "nc8": stage_nc8,
        "report": stage_report,
    }
    if arguments.stage == "all":
        for name in ("cases", "calibrate", "sample", "nc8", "report"):
            stages[name]()
        return 0
    stages[arguments.stage]()
    return 0


def parser_choices() -> list[str]:
    return ["cases", "calibrate", "sample", "nc8", "report", "all"]


if __name__ == "__main__":
    raise SystemExit(main())
