"""Fit and score the bar of the question the chat seat actually asks.

The seat's production question is the seven-rule decomposition prompt
(``MODEL_INSTRUCTIONS``), answered with a verdict, the rule, the quoted words
and the answer's own probability that the name breaks a rule. The reader takes
a break when the answer grounds one and that probability clears the bar fitted
for the seat's model, so the bar and the question it answers are measured on
the same prompt the reader sends.

This script puts that prompt to the seat's model over the bake-off's labelled
holdout, fits the bar under the recorded rule, then scores the floor controls,
the 314-name sample and the seat's own reading of the NC-8 cases. The adopted
whole-rule reader's verdicts and the NC-8 attribution probabilities were read
at the live rules version by an earlier run and are reused at zero cost.

Run from a checkout whose environment carries the OpenRouter credentials::

    CHAT_SEAT_WORK=<run work dir> uv run --no-sync python \\
        docs/evidence/fragments/decision-reading-lifts-sn-quality/chat-seat-moved.py
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
FRAGMENTS = HERE.parent
SOURCE = HERE / "both-readers-calibrated.py"
BAKEOFF = HERE / "chat-reader-bakeoff.json"
PRIOR = HERE / "both-readers-calibrated.json"
OUTPUT = HERE / "chat-seat-moved.json"

EXPECTED_RULES_VERSION = "3.17"
SPEND_CEILING = 5.0
SPENT_BEFORE_USD = 0.23851903
WORKERS = 8

#: The rules-3.16 readings an earlier run took, one file per population: the
#: adopted reader's verdicts, and the NC-8 attribution probabilities. Its
#: verdicts are the comparison arm; the attribution question is a production
#: instrument of its own and is reported as such.
REFERENCE_WORK = Path(
    os.environ.get(
        "CHAT_SEAT_REFERENCE_WORK",
        str(
            Path.home()
            / ".config/reckon/crew/runs"
            / "r-20261207T123237162936-names-follow-the-rules-s11/work/calibrate-3.16"
        ),
    )
)
#: The receipt directory the reading is scored against. It is required rather
#: than defaulted: a fallback path silently scores the measurement against
#: whatever answers happen to sit there, which reads as a reproducible number
#: and is not one.
if not os.environ.get("CHAT_SEAT_WORK"):
    raise SystemExit(
        "set CHAT_SEAT_WORK to the directory holding reads-production.jsonl, so "
        "the reading is scored against the receipts it was taken with"
    )
WORK = Path(os.environ["CHAT_SEAT_WORK"])
READS = WORK / "reads-production.jsonl"
if not READS.exists():
    raise SystemExit(f"no receipts at {READS}")


def load_harness() -> Any:
    #: The harness keeps its stage files under a run directory of its own; point
    #: that at this run's work tree when nothing names one, so the measurement
    #: never writes into a run that has since gone read-only.
    os.environ.setdefault("BOTH_READERS_WORK", str(WORK / "harness-work"))
    spec = importlib.util.spec_from_file_location("reader_measurement_source", SOURCE)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {SOURCE}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def question_sha256() -> str:
    """The hash of the prompt the seat sends, rules text included."""
    from iter_codex.standard_names import name_reading

    return hashlib.sha256(name_reading._instructions().encode("utf-8")).hexdigest()


def whole_rule_question_sha256() -> str:
    """The hash of the whole-rule question the adopted reader asks."""
    from iter_codex.standard_names import name_reading

    instructions = name_reading.whole_rule_question()["breaks"]["instructions"]
    return hashlib.sha256(instructions.encode("utf-8")).hexdigest()


def receipts(path: Path) -> dict[str, dict]:
    done: dict[str, dict] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                done[str(row["key"])] = row
    return done


def append_receipt(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, default=str) + "\n")


def read_one(row: dict, string_read: Any) -> dict:
    """Put one name to the seat exactly as the reader does, and keep the answer."""
    from iter_codex.standard_names import name_reading

    messages = name_reading.model_messages(row, string_read)
    try:
        answer, cost = name_reading.ask_model(messages)
    except Exception as exc:  # noqa: BLE001 - a refusal is a recorded outcome
        return {
            "verdict": "",
            "probability": None,
            "rule": "",
            "words": [],
            "quote": False,
            "reason": "",
            "cost": 0.0,
            "error": (type(exc).__name__ + ": " + str(exc))[:400],
        }
    return {
        "verdict": answer.verdict,
        "probability": name_reading.probability_of_break(answer),
        "rule": answer.rule,
        "words": list(answer.words),
        "quote": answer.quote,
        "reason": answer.reason,
        "cost": cost,
        "error": "",
    }


def read_population(harness: Any, name: str, rows: list[dict], version: str) -> dict:
    """Read every row of one population with the production question."""
    from iter_codex.standard_names.audits import build_rules_read

    done = receipts(READS)
    string_reads = build_rules_read(rows, version)
    pending = [
        row
        for row in rows
        if f"{name}|{row['sn_id']}" not in done
        and string_reads.state_for(str(row["sn_id"])) is not None
    ]
    if pending:

        def work(row: dict) -> tuple[str, dict]:
            key = f"{name}|{row['sn_id']}"
            state = string_reads.state_for(str(row["sn_id"]))
            return key, read_one(row, state)

        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            for key, receipt in pool.map(work, pending):
                receipt["key"] = key
                append_receipt(READS, receipt)
                done[key] = receipt
    out = {}
    for row in rows:
        key = f"{name}|{row['sn_id']}"
        state = string_reads.state_for(str(row["sn_id"]))
        out[str(row["sn_id"])] = {
            "answer": done.get(key),
            "string_breaks": state is not None and state.result == RESULT_BREAKS,
            "row": row,
        }
    return out


RESULT_BREAKS = "breaks_a_rule"


def seat_breaks(entry: dict, bar: float) -> bool:
    """Whether the reader, as production runs it, calls this name a break.

    A break is the union the reader takes: the string reader's exact findings,
    plus a model break the answer grounds and whose own probability clears the
    bar.
    """
    from iter_codex.standard_names import name_reading

    record = entry["answer"]
    if not record or record.get("error"):
        return bool(entry["string_breaks"])
    answer = name_reading.NameModelAnswer(
        verdict=str(record.get("verdict") or ""),
        probability_of_break=record.get("probability"),
        rule=str(record.get("rule") or ""),
        words=list(record.get("words") or []),
        quote=str(record.get("quote") or ""),
        reason=str(record.get("reason") or ""),
    )
    verdict, _rule, _words, reason = name_reading.grounded_verdict(answer, entry["row"])
    model_break = verdict == RESULT_BREAKS and not reason
    if model_break:
        probability = name_reading.probability_of_break(answer)
        # An unreadable probability is refused, not taken as a break: the
        # reader must not accept an answer that bypasses the bar.
        if probability is None or probability < bar:
            model_break = False
    return bool(model_break or entry["string_breaks"])


def candidate_bars(entries: list[dict]) -> list[float]:
    seen = {
        round(float(entry["answer"]["probability"]), 6)
        for entry in entries
        if entry["answer"] and entry["answer"].get("probability") is not None
    }
    seen.add(math.nextafter(1.0, math.inf))
    return sorted(seen)


def counts_at(entries: list[dict], labels: list[int], bar: float) -> tuple[int, int]:
    flagged = [seat_breaks(entry, bar) for entry in entries]
    defects = sum(
        1 for flag, label in zip(flagged, labels, strict=True) if flag and label
    )
    alarms = sum(
        1 for flag, label in zip(flagged, labels, strict=True) if flag and not label
    )
    return defects, alarms


def fit_bar(
    entries: list[dict],
    labels: list[int],
    floor_entries: list[dict],
    floor_labels: list[int],
    floor_alarm_limit: int = 1,
) -> dict:
    """Most recalled holdout breaks under both false-alarm bounds.

    The holdout bound is the recorded ten percent. The floor bound is the
    acceptance gate the seat is held to, one false alarm of thirteen
    conforming controls; a bar that breaches it is not a candidate however
    well it recalls.
    """
    negatives = sum(1 for label in labels if label == 0)
    allowed = math.floor(0.1 * negatives)
    best: tuple[tuple, dict] | None = None
    for bar in candidate_bars(entries):
        defects, alarms = counts_at(entries, labels, bar)
        floor_defects, floor_alarms = counts_at(floor_entries, floor_labels, bar)
        if alarms > allowed or floor_alarms > floor_alarm_limit:
            continue
        key = (defects, -alarms, bar)
        if best is None or key > best[0]:
            best = (
                key,
                {
                    "bar": bar,
                    "defects": defects,
                    "alarms": alarms,
                    "floor_defects": floor_defects,
                    "floor_alarms": floor_alarms,
                },
            )
    if best is None:
        raise RuntimeError("no candidate bar meets both false-alarm bounds")
    return {
        **best[1],
        "allowed_alarms": allowed,
        "floor_negatives": sum(1 for label in floor_labels if label == 0),
        "floor_alarm_limit": floor_alarm_limit,
    }


def adopted_probabilities() -> dict[str, float | None]:
    """The adopted reader's rules-3.16 whole-rule probabilities by name."""
    out: dict[str, float | None] = {}
    for population in ("holdout", "floor", "sample"):
        path = REFERENCE_WORK / f"reads-{population}-3.16.jsonl"
        if not path.exists():
            continue
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("reader") != "decisions":
                continue
            key = str(row.get("key") or "")
            name = key.split("|", 1)[1] if key.startswith("decisions|") else key
            out[name] = row.get("probability")
    return out


def replaced_spellings() -> dict[str, str]:
    """Every rename a later repair recorded, old spelling to new.

    A name the sample scored can be renamed between readings. The repair record
    beside the reading names which spelling replaced it, so a name that no
    longer resolves is reported as a recorded replacement rather than read as a
    vanished name.
    """
    path = FRAGMENTS / "names-follow-the-rules/flag-causes-repairs.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    return {
        row["name"]: row["successor"]
        for row in record.get("repairs") or []
        if row.get("name") and row.get("successor")
    }


def refined_successors(names: list[str]) -> dict[str, str]:
    """Every successor the graph records for these names, old name to new.

    A name that is no longer live was either renamed or refined into a
    successor, and the graph carries a `REFINED_FROM` edge from the successor in
    the second case. Reading that edge lets a name that stopped resolving be
    reported as a recorded refinement rather than a vanished name.
    """
    if not names:
        return {}
    from iter_codex.graph.client import GraphClient
    from iter_codex.standard_names.domain_audit import (
        LIVE_NAME_STAGES as LIVE_STAGES,
    )

    client = GraphClient()
    try:
        rows = client.query(
            """
            MATCH (sn:StandardName) WHERE sn.id IN $names
            MATCH (src:StandardName)-[:REFINED_FROM]->(sn)
            RETURN sn.id AS name, src.id AS successor, src.name_stage AS stage
            """,
            names=names,
        )
    finally:
        client.close()
    return {
        row["name"]: row["successor"] for row in rows if row["stage"] in LIVE_STAGES
    }


def sample_population(harness: Any) -> tuple[list[dict], dict]:
    """The 314 names the modelled sample scored, resolved as live rows."""
    from iter_codex.standard_names.audits import live_name_rows

    project = json.loads(PRIOR.read_text())
    names = set(project["sample"]["probabilities"])
    live = {row["sn_id"]: harness.norm_row(row) for row in live_name_rows()}
    design = dict(project["sample"]["design"])
    design["reused_from"] = "the calibrated reference sample"
    replaced = replaced_spellings()
    refined = refined_successors(sorted(names - set(live)))
    dropped = []
    for name in sorted(names - set(live)):
        for kind, table in (("renamed_to", replaced), ("refined_into", refined)):
            successor = table.get(name)
            if successor and successor in live:
                names.discard(name)
                dropped.append({"name": name, kind: successor})
                break
    design["replaced_since_the_reference_reading"] = dropped
    missing = sorted(names - set(live))
    if missing:
        raise RuntimeError(f"live sample is missing {len(missing)} names")
    return [live[name] for name in sorted(names)], design


def score_sample(harness: Any, rows: list[dict], bar: float, version: str) -> dict:
    reads = read_population(harness, "sample", rows, version)
    entries = [reads[str(row["sn_id"])] for row in rows]
    adopted = adopted_probabilities()
    from iter_codex.standard_names import name_reading

    chat_flags = [seat_breaks(entry, bar) for entry in entries]
    adopted_flags = [
        adopted.get(str(row["sn_id"])) is not None
        and float(adopted[str(row["sn_id"])]) >= name_reading.ADOPTED_THRESHOLD
        for row in rows
    ]
    agree = sum(1 for a, b in zip(chat_flags, adopted_flags, strict=True) if a == b)
    disagreements = [
        str(row["sn_id"])
        for row, a, b in zip(rows, chat_flags, adopted_flags, strict=True)
        if a != b
    ]
    refusals = sum(
        1 for entry in entries if not entry["answer"] or entry["answer"].get("error")
    )

    def cost(entry: dict) -> float:
        return float((entry["answer"] or {}).get("cost") or 0.0)

    return {
        "scored": len(rows),
        "refusals": refusals,
        "thresholds": {"chat": bar, "adopted": name_reading.ADOPTED_THRESHOLD},
        "agreement_with_adopted": harness.rate(agree, len(rows)),
        "disagreement_names": disagreements,
        "break_share": harness.rate(sum(chat_flags), len(rows)),
        "spend_usd": round(sum(cost(entry) for entry in entries), 8),
    }


def nc8_reading(harness: Any, version: str, bar: float) -> dict:
    """The seat's own reading of the 24 NC-8 cases, beside the adopted reader."""
    from iter_codex.standard_names import name_reading

    cases = harness.stage_cases()["cases"]
    rows = [case["record"] for case in cases]
    reads = read_population(harness, "nc8", rows, version)
    entries = [reads[str(row["sn_id"])] for row in rows]
    breaks = [seat_breaks(entry, bar) for entry in entries]
    costs = sum(float((entry["answer"] or {}).get("cost") or 0.0) for entry in entries)
    adopted = adopted_probabilities()
    adopted_flags = [
        adopted.get(str(row["sn_id"])) is not None
        and float(adopted[str(row["sn_id"])]) >= name_reading.ADOPTED_THRESHOLD
        for row in rows
    ]
    agree = sum(1 for a, b in zip(breaks, adopted_flags, strict=True) if a == b)
    return {
        "cases": len(rows),
        "seat_breaks": harness.rate(sum(breaks), len(rows)),
        "adopted_breaks": harness.rate(sum(adopted_flags), len(rows)),
        "agreement": harness.rate(agree, len(rows)),
        "spend_usd": round(costs, 8),
    }


def bakeoff_reading(model: str) -> dict:
    """The bake-off's reading for this model, at the version it was taken."""
    record = json.loads(BAKEOFF.read_text())
    for reader in record["readers"]:
        if reader["model"] == model:
            return {
                "source": BAKEOFF.name,
                "rules_version": record["rules_version"],
                "bar": reader["bar"],
                "detections": reader["detections"],
                "false_alarms": reader["false_alarms"],
                "agreement_with_adopted": reader["agreement_with_adopted"],
                "nc8_agreement": reader["nc8_agreement"],
            }
    raise RuntimeError(f"the bake-off holds no reading for {model}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--floor-only", action="store_true")
    parser.add_argument("--allow-bar-change", action="store_true")
    parser.add_argument(
        "--score-at-configured-bar",
        action="store_true",
        help=(
            "score at the seat's configured bar and record the criterion's own "
            "optimum beside it, for a text whose fit lands off the configured "
            "bar while the setting is not this script's to change"
        ),
    )
    args = parser.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)

    from iter_codex.standard_names import name_reading

    harness = load_harness()
    seat = name_reading.chat_seat()
    if name_reading.rules_version() != EXPECTED_RULES_VERSION:
        raise RuntimeError("the rules file has moved from the fitted version")
    version = name_reading.rules_version()

    floor_rows, floor_labels, _dropped = harness.floor_population()
    floor = read_population(harness, "floor", floor_rows, version)
    floor_entries = [floor[str(row["sn_id"])] for row in floor_rows]
    for bar in candidate_bars(floor_entries):
        defects, alarms = counts_at(floor_entries, floor_labels, bar)
        print(
            f"floor bar {bar:<10} defects {defects}/17 alarms {alarms}/13", flush=True
        )
    spent = sum(
        float((entry["answer"] or {}).get("cost") or 0.0) for entry in floor_entries
    )
    print(f"floor reads {len(floor_entries)}, spend ${spent:.8f}", flush=True)
    if args.floor_only:
        return 0

    holdout_rows, holdout_labels, _dropped, _unresolved = harness.holdout_population()
    holdout = read_population(harness, "holdout", holdout_rows, version)
    holdout_entries = [holdout[str(row["sn_id"])] for row in holdout_rows]
    fit = fit_bar(holdout_entries, holdout_labels, floor_entries, floor_labels)
    bar = fit["bar"]
    print(
        f"fit: bar {bar} holdout {fit['defects']}/82 {fit['alarms']}/212"
        f" (allowance {fit['allowed_alarms']}); floor {fit['floor_defects']}/17"
        f" {fit['floor_alarms']}/13 (limit {fit['floor_alarm_limit']})",
        flush=True,
    )
    criterion_bar = bar
    if args.score_at_configured_bar:
        bar = seat.threshold
    elif abs(criterion_bar - seat.threshold) > 1e-12 and not args.allow_bar_change:
        raise RuntimeError(
            f"the fitted bar {criterion_bar!r} differs from the seat's"
            f" {seat.threshold!r}"
        )
    holdout_defects, holdout_alarms = counts_at(holdout_entries, holdout_labels, bar)
    defects, alarms = counts_at(floor_entries, floor_labels, bar)
    floor_report = {
        "bar": bar,
        "defects": harness.rate(defects, 17),
        "conforming": harness.rate(alarms, 13),
    }
    sample_rows, sample_design = sample_population(harness)
    sample = score_sample(harness, sample_rows, bar, version)
    sample["design"] = sample_design
    nc8 = nc8_reading(harness, version, bar)

    spend = round(
        spent
        + sum(
            float((entry["answer"] or {}).get("cost") or 0.0)
            for entry in holdout_entries
        )
        + sample["spend_usd"]
        + nc8["spend_usd"],
        8,
    )
    record = {
        "status": "complete",
        "seat": name_reading.MODEL_SEAT,
        "model": seat.model,
        "question": "the seat's own decomposition prompt, rules text included",
        "question_sha256": question_sha256(),
        "whole_rule_question_sha256": whole_rule_question_sha256(),
        "rules_version": version,
        "fitted_bar": bar,
        "bar_fitted_on": {
            "population": "the final holdout's adjudicated reference labels",
            "size": len(holdout_rows),
            "positives": sum(holdout_labels),
            "false_alarm_allowance": fit["allowed_alarms"],
            "criterion": "maximise holdout recall subject to holdout false "
            "alarms at no more than ten percent and at most one false alarm of "
            "the floor's conforming controls; ties to fewer holdout false "
            "alarms, then the larger bar",
            "holdout": {
                "defects": holdout_defects,
                "false_alarms": holdout_alarms,
            },
            "criterion_optimum": {
                "bar": criterion_bar,
                "holdout": {
                    "defects": fit["defects"],
                    "false_alarms": fit["alarms"],
                },
                "note": (
                    "the criterion's own optimum at this rules text, recorded "
                    "beside the bar the reader is scored at so the difference "
                    "stays visible rather than being rounded away"
                )
                if abs(criterion_bar - bar) > 1e-12
                else None,
            },
            "floor_constraint": {
                "false_alarm_limit": fit["floor_alarm_limit"],
                "of": fit["floor_negatives"],
                "false_alarms": fit["floor_alarms"],
            },
        },
        "decision": {
            "branch": "the bar is fitted on the question production asks",
            "production_change": "the chat seat's decomposition prompt elicits "
            "the answer's own probability_of_break, and validate_answer refuses "
            "a grounded break below chat_seat().threshold and any break whose "
            "probability is unreadable, so the configured bar gates the live "
            "reader and no answer bypasses it",
            "consumers": "the model and the bar live together under "
            "[tool.iter-codex.sn-name-reading]; settings reads both from that "
            "section, and name_reading.chat_seat() resolves the pair and "
            "refuses any model or bar other than the measured one, whichever "
            "source it arrived from",
        },
        "acceptance": {
            "detection_at_least": "13 of 17",
            "false_alarms_at_most": "1 of 13",
            "met": bool(defects >= 13 and alarms <= 1),
        },
        "floor": floor_report,
        "sample": sample,
        "nc8": nc8,
        "bakeoff_at_3_13": bakeoff_reading(seat.model),
        "spend": {
            "usd": spend,
            "spent_before_usd": SPENT_BEFORE_USD,
            "total_usd": round(spend + SPENT_BEFORE_USD, 8),
            "ceiling_usd": SPEND_CEILING,
            "reused_reference_verdicts": True,
        },
        "work_dir": str(WORK),
    }
    harness.write_json(OUTPUT, record)
    print(
        f"bar {bar} → floor {defects}/17, {alarms}/13; sample "
        f"{sample['agreement_with_adopted']['count']}/{sample['scored']}; "
        f"spend ${spend}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
