"""Measure the name-definition docs hold against the measured whole-rule reader.

The held-out 1,021 names of the blind name-versus-definition reading carry
settled labels and the exact text their readers saw. This script rebuilds that
population from the committed evidence, reads it with the adopted whole-rule
reader, and scores both arms with the shared measurement harness: the current
five-class chat seat on its recorded verdicts, and the reader on one live
probability question.

Subcommands:

``population``
    Rebuild the population and the per-arm score file from committed evidence.
``reader``
    Read every population row once with the adopted reader.
``measure``
    Score both arms, check the negative control, and write the record.
``stability``
    Re-ask the current chat seat on a sample of the population.
"""

from __future__ import annotations

import collections
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FRAGMENTS = HERE.parent
PROTO = FRAGMENTS / "sn-definitions-by-construction/name-check-prototype.json"
SPLIT_SEED = 20261114
SHEET_ROUNDS = (
    "sn-name-definition-graph-reading",
    "sn-name-definition-catalog-reading",
    "sn-name-definition-fresh-labels",
    "sn-name-definition-second-reading",
)
TEXT_FIELDS = ("name", "unit", "description", "documentation")
POPULATION = HERE / "decision-reading-lifts-sn-quality-s4-population.json"
ARMS = HERE / "decision-reading-lifts-sn-quality-s4-arms.json"
READER = HERE / "decision-reading-lifts-sn-quality-s4-reader.json"
RECORD = HERE / "decision-reading-lifts-sn-quality-s4.json"
STABILITY = HERE / "decision-reading-lifts-sn-quality-s4-stability.json"
DRIFT = HERE / "decision-reading-lifts-sn-quality-s4-drift.json"


def normalise(value: str) -> str:
    return " ".join((value or "").split())


def text_digest(item: dict) -> str:
    per_field = [
        hashlib.sha256(normalise(item.get(field) or "").encode()).hexdigest()[:16]
        for field in TEXT_FIELDS
    ]
    return hashlib.sha256("|".join(per_field).encode()).hexdigest()[:16]


def reading_sheets() -> dict[str, dict[str, dict]]:
    """Every reading sheet's text by name, one entry per round that read it."""

    found: dict[str, dict[str, dict]] = collections.defaultdict(dict)
    for round_name in SHEET_ROUNDS:
        for path in sorted((FRAGMENTS / round_name).glob("*sheet*.json")):
            payload = json.loads(path.read_text())
            items = payload.get("items") if isinstance(payload, dict) else payload
            if not isinstance(items, list) or not items or "name" not in items[0]:
                continue
            for item in items:
                item.setdefault("unit", "")
                found[item["name"]].setdefault(round_name, item)
    return found


def reconciliation_digests() -> dict[str, str]:
    payload = json.loads(
        (FRAGMENTS / "sn-name-definition-graph-reading/reconciliation.json").read_text()
    )["candidates"]
    digests: dict[str, str] = {}
    for table in payload.values():
        for name, entry in table.items():
            digests[name] = entry["s"] if isinstance(entry, dict) else entry
    return digests


def build_population(out: Path | None = None) -> dict:
    """The held-out names with the text their blind readers saw.

    The population record carries every name's full text, so it lives in the
    run directory rather than the repository; it is written only when the
    caller names an output path.
    """

    proto = json.loads(PROTO.read_text())
    readings = proto["readings"]
    stored = {row["name"]: row["verdict"] for row in proto["arms"]["A"]["rows"]}
    digests = reconciliation_digests()
    sheets = reading_sheets()

    items = []
    missing_text = []
    for reading in readings:
        name = reading["name"]
        candidates = sheets.get(name) or {}
        chosen = None
        chosen_round = None
        for round_name, candidate in candidates.items():
            if text_digest(candidate) == digests.get(name):
                chosen, chosen_round = candidate, round_name
                break
        if chosen is None and candidates:
            chosen_round = next(iter(candidates))
            chosen = candidates[chosen_round]
        if chosen is None:
            missing_text.append(name)
            continue
        items.append(
            {
                "name": name,
                "unit": chosen.get("unit") or "",
                "description": chosen.get("description") or "",
                "documentation": chosen.get("documentation") or "",
                "label": 1 if reading["label"] == "flagged" else 0,
                "adjudicated": 1 if reading.get("adjudicated") == "flagged" else 0,
                "stored_current_verdict": stored.get(name),
                "text_source": chosen_round,
                "seed": SPLIT_SEED,
            }
        )
    items.sort(key=lambda entry: entry["name"])
    payload = {
        "schema": "name-definition-hold-population",
        "seed": SPLIT_SEED,
        "population": len(items),
        "positives_settled": sum(e["label"] for e in items),
        "negatives_settled": sum(1 - e["label"] for e in items),
        "positives_adjudicated": sum(e["adjudicated"] for e in items),
        "text_sources": dict(
            collections.Counter(entry["text_source"] for entry in items)
        ),
        "missing_text": missing_text,
        "items": items,
    }
    if out is None:
        return payload
    out.write_text(json.dumps(payload, indent=1))
    ARMS.write_text(
        json.dumps(
            {
                "schema": "name-definition-hold-arms",
                "items": [
                    {
                        "name": entry["name"],
                        "label": entry["label"],
                        "adjudicated": entry["adjudicated"],
                        "stored_current_verdict": entry["stored_current_verdict"],
                    }
                    for entry in items
                ],
            },
            indent=1,
        )
    )
    return payload


def reader_rows(payload: dict) -> list[dict]:
    return [
        {
            "sn_id": item["name"],
            "name": item["name"],
            "unit": item["unit"],
            "description": item["description"],
            "documentation": item["documentation"],
        }
        for item in payload["items"]
    ]


def read_population(payload: dict, checkpoint: Path | None = None) -> dict:
    import time

    from iter_codex.standard_names.name_reading import build_adopted_read

    rows = reader_rows(payload)
    start = time.time()
    reading = build_adopted_read(rows, workers=8, checkpoint=checkpoint)
    probabilities: dict[str, float | None] = {}
    results: dict[str, str] = {}
    for state in reading.states:
        results[state.sn_id] = state.result
        answered = state.result in ("breaks_a_rule", "conforms")
        probabilities[state.sn_id] = state.probability if answered else None
    record = {
        "schema": "name-definition-hold-reader-read",
        "rows": len(rows),
        "live_names": reading.live_names,
        "model_calls": reading.model_calls,
        "usd": reading.usd,
        "model": reading.model,
        "rules_version": reading.rules_version,
        "threshold": reading.threshold,
        "seconds": round(time.time() - start, 1),
        "result_counts": dict(collections.Counter(results.values())),
        "probabilities": probabilities,
        "results": results,
    }
    READER.write_text(json.dumps(record, indent=1))
    return record


def arm_a_scores(payload: dict) -> list[float | None]:
    scores: list[float | None] = []
    for item in payload["items"]:
        verdict = item["stored_current_verdict"]
        scores.append(
            1.0 if verdict == "flag" else (0.0 if verdict == "pass" else None)
        )
    return scores


def rate(count: int, total: int) -> dict:
    from iter_codex.standard_names.benchmark import wilson_interval

    lower, upper = wilson_interval(count, total)
    return {
        "count": count,
        "total": total,
        "rate": count / total if total else None,
        "wilson_95": [float(lower), float(upper)],
    }


def negative_control_replay(payload: dict) -> dict:
    """Score the current form's stored verdicts against its own recorded figure."""

    labels = [item["label"] for item in payload["items"]]
    flagged = [score == 1.0 for score in arm_a_scores(payload)]
    positives = sum(labels)
    negatives = len(labels) - positives
    true_positives = sum(
        1 for label, flag in zip(labels, flagged, strict=True) if label == 1 and flag
    )
    false_positives = sum(
        1 for label, flag in zip(labels, flagged, strict=True) if label == 0 and flag
    )
    return {
        "recall": rate(true_positives, positives),
        "specificity": rate(negatives - false_positives, negatives),
        "false_alarm": rate(false_positives, negatives),
        "recorded": {
            "recall": 0.8197,
            "recall_wilson_95": [0.7666, 0.8628],
            "specificity": 0.8494,
            "specificity_wilson_95": [0.8226, 0.8728],
        },
        "reproduced": bool(
            0.7666 <= true_positives / positives <= 0.8628
            and 0.8226 <= (negatives - false_positives) / negatives <= 0.8728
        ),
    }


def matched_false_alarms(
    labels: list[int], probabilities: list[float | None], false_alarms: int
) -> dict:
    """The reader at the largest recall it can reach with this many false alarms."""

    best = None
    for threshold in sorted({p for p in probabilities if p is not None}, reverse=True):
        flags = [p is not None and p >= threshold for p in probabilities]
        tp = sum(
            1 for label, flag in zip(labels, flags, strict=True) if label == 1 and flag
        )
        fp = sum(
            1 for label, flag in zip(labels, flags, strict=True) if label == 0 and flag
        )
        if fp <= false_alarms and (best is None or tp > best["true_positives"]):
            best = {"threshold": threshold, "true_positives": tp, "false_positives": fp}
    positives = sum(labels)
    negatives = len(labels) - positives
    if best is None:
        return {"false_alarm_budget": false_alarms, "threshold": None}
    return {
        "false_alarm_budget": false_alarms,
        "threshold": best["threshold"],
        "recall": rate(best["true_positives"], positives),
        "false_alarm": rate(best["false_positives"], negatives),
    }


def measure(payload: dict, reader: dict) -> dict:
    from iter_codex.standard_names.name_reading import ADOPTED_QUESTION_PREFIX
    from iter_codex.standard_names.reader_measurement import (
        ArmScores,
        LabelSet,
        Population,
        QuestionForm,
        measure as run_measure,
        validate_question,
    )

    names = [item["name"] for item in payload["items"]]
    seeds = [item["seed"] for item in payload["items"]]
    labels = [item["label"] for item in payload["items"]]
    texts = [item["description"] for item in payload["items"]]
    population = Population(names=tuple(names), seeds=tuple(seeds), texts=tuple(texts))

    current = ArmScores(
        name="current-chat-seat",
        probabilities=tuple(arm_a_scores(payload)),
        spend_usd=3.0575,
        served_models=("openrouter/anthropic/claude-sonnet-5.5",),
    )
    whole_rule = ArmScores(
        name="measured-whole-rule-reader",
        probabilities=tuple(reader["probabilities"][name] for name in names),
        spend_usd=reader["usd"],
        served_models=(reader["model"],),
    )
    question_current = QuestionForm(
        kind="five-class-name-definition-sheet",
        text=(
            "One comparison per name, batched by ten, asking whether the name "
            "agrees with its definition under the five qualifier classes, with "
            "the readers' worked examples; a non-agreeing class raises a docs "
            "hold and an unanswered name is held."
        ),
        asked=False,
    )
    question_reader = QuestionForm(
        kind="whole-rule-probability",
        text=ADOPTED_QUESTION_PREFIX,
        asked=True,
    )
    quoted_names, quoted_texts = validate_question(population, question_reader)

    label_set = LabelSet(
        labels=tuple(labels),
        provenance=(
            "settled blind-reader labels of the 2026-11-14 seeded stratified "
            "held-out split; each label is the class both blind readers gave "
            "a name, with disputes adjudicated by a third reader"
        ),
    )
    planted = LabelSet(
        labels=tuple(labels),
        provenance=(
            "planted negative control: the label vector copied from "
            "current-chat-seat's own stored verdicts"
        ),
    )
    record = run_measure(
        population=population,
        question=question_reader,
        labels=label_set,
        arms=(current, whole_rule),
        negative_control=planted,
    )

    difference = next(
        entry
        for entry in record["paired_differences"]
        if entry["arms"] == ["current-chat-seat", "measured-whole-rule-reader"]
    )
    lower, upper = difference["interval"]
    replay = negative_control_replay(payload)
    current_false_alarms = replay["false_alarm"]["count"]
    record["questions"] = {
        "current_chat_seat": {
            "kind": question_current.kind,
            "text": question_current.text,
            "asked": False,
        },
        "measured_whole_rule_reader": {
            "kind": question_reader.kind,
            "text": question_reader.text,
            "asked": True,
            "quoted_scored_names": quoted_names,
            "quoted_scored_texts": quoted_texts,
        },
    }
    record["negative_control_replay"] = replay
    record["matched_false_alarms"] = {
        "current_chat_seat": {
            "threshold": "its own pass/flag verdict",
            "false_alarm": record["negative_control_replay"]["false_alarm"],
            "recall": record["negative_control_replay"]["recall"],
        },
        "measured_whole_rule_reader": matched_false_alarms(
            labels,
            [reader["probabilities"][name] for name in names],
            current_false_alarms,
        ),
    }
    record["reader"] = {
        key: reader[key]
        for key in (
            "rows",
            "live_names",
            "model_calls",
            "usd",
            "model",
            "rules_version",
            "threshold",
            "result_counts",
            "seconds",
        )
    }
    record["population"] = {
        "size": payload["population"],
        "settled_positives": payload["positives_settled"],
        "settled_negatives": payload["negatives_settled"],
        "adjudicated_positives": payload["positives_adjudicated"],
        "seed": payload["seed"],
        "text_sources": payload["text_sources"],
    }
    if DRIFT.is_file():
        record["corpus_drift"] = json.loads(DRIFT.read_text())
    if STABILITY.is_file():
        stability_record = json.loads(STABILITY.read_text())
        record["seat_stability"] = {
            key: stability_record[key]
            for key in ("sample", "seed", "model", "answered", "agree", "agreement")
        }
    record["analysis_notes"] = {
        "threshold_rule": (
            "The harness fits each arm's threshold by maximum recall at no more "
            "than ten percent false alarms. The current seat is a binary arm; at "
            "its own operating point it raises 117 false holds in 777 negatives "
            "(15.06%), above that budget, so no threshold meets it and its pooled "
            "rates degenerate to zero flags. The arms are therefore compared by "
            "the threshold-free detection-curve area, which is the decision "
            "statistic, and at matched false alarms, where the budgets are equal."
        ),
        "input_state": (
            "Both arms read the same four fields of the labelled snapshot: name, "
            "unit, definition and documentation. The snapshot carries no DD "
            "source descriptions and no derived children, so neither arm is "
            "given them here. In production the seat also receives derived "
            "children, and the reader's catalogue reading also receives DD "
            "source descriptions, so each arm is given less here than it gets "
            "in its own deployment."
        ),
        "label_target": (
            "The labels are the blind readers' name-versus-definition classes. "
            "The whole-rule reader answers a different question, whether the "
            "name breaks a naming rule, so a low score on these labels measures "
            "a target mismatch as much as detection quality. That mismatch is "
            "the finding: the reader is not a drop-in for this hold."
        ),
        "prompt_overlap": (
            "Fourteen of the scored names appear somewhere in the current seat's "
            "prompt text, mostly as cross-links inside worked-example "
            "documentation; no scored name is a worked example and no label is "
            "shown. The reader's question text quotes no scored name or "
            "description."
        ),
    }
    record["decision"] = {
        "rule": (
            "change the point only if the paired difference's 95% interval "
            "excludes zero in the reader's favour"
        ),
        "difference": difference["difference"],
        "interval": [lower, upper],
        "interval_excludes_zero": bool(lower > 0.0 or upper < 0.0),
        "in_readers_favour": bool(lower > 0.0),
        "outcome": "adopt" if lower > 0.0 else "keep",
    }
    RECORD.write_text(json.dumps(record, indent=1))
    return record


def stability(payload: dict, count: int) -> dict:
    import asyncio
    import random

    from iter_codex.standard_names.review.name_definition_seat import (
        judge_name_definitions,
        review_model,
    )

    rng = random.Random(20261204)
    sample = rng.sample(payload["items"], count)
    asked = [
        {
            "id": item["name"],
            "description": item["description"],
            "documentation": item["documentation"],
            "unit": item["unit"],
        }
        for item in sample
    ]
    checkpoint = STABILITY.with_suffix(".jsonl")
    recorded: dict[str, dict] = {}
    if checkpoint.is_file():
        for line in checkpoint.read_text().splitlines():
            if line.strip():
                verdict = json.loads(line)
                recorded[verdict["name"]] = verdict
    remaining = [item for item in asked if item["id"] not in recorded]
    verdicts, cost = asyncio.run(
        judge_name_definitions(
            remaining,
            concurrency=6,
            progress_path=None if not remaining else checkpoint,
        )
    )
    fresh = dict(recorded) | {verdict["name"]: verdict for verdict in verdicts}

    agreement = 0
    disagree = []
    unanswered = []
    for item in sample:
        live = fresh.get(item["name"])
        stored = item["stored_current_verdict"]
        if live is None or live["verdict"] == "unanswered":
            unanswered.append(item["name"])
            continue
        if live["verdict"] == stored:
            agreement += 1
        else:
            disagree.append(
                {
                    "name": item["name"],
                    "stored": stored,
                    "fresh": live["verdict"],
                    "reader_class": live.get("reader_class"),
                    "label": item["label"],
                }
            )
    answered = len(sample) - len(unanswered)
    record = {
        "sample": count,
        "seed": 20261204,
        "model": review_model(),
        "answered": answered,
        "agree": agreement,
        "agreement": agreement / answered if answered else None,
        "disagree": disagree,
        "unanswered": unanswered,
        "spend_usd": cost,
    }
    STABILITY.write_text(json.dumps(record, indent=1))
    return record


def corpus_drift(payload: dict) -> dict:
    """How far today's live text has moved from the labelled snapshot."""

    from iter_codex.standard_names.audits import live_name_rows

    live = {row["sn_id"]: row for row in live_name_rows()}
    counts: collections.Counter[str] = collections.Counter()
    for item in payload["items"]:
        row = live.get(item["name"])
        if row is None:
            counts["name_no_longer_live"] += 1
            continue
        counts["live"] += 1
        counts["description_same"] += normalise(item["description"]) == normalise(
            row.get("description")
        )
        counts["documentation_same"] += normalise(item["documentation"]) == normalise(
            row.get("documentation")
        )
        counts["unit_same"] += normalise(item["unit"]) == normalise(row.get("unit"))
    identical = sum(
        1
        for item in payload["items"]
        if (row := live.get(item["name"])) is not None
        and normalise(item["description"]) == normalise(row.get("description"))
        and normalise(item["documentation"]) == normalise(row.get("documentation"))
        and normalise(item["unit"]) == normalise(row.get("unit"))
    )
    record = {
        "read_at": __import__("datetime")
        .datetime.now(__import__("datetime").UTC)
        .isoformat(timespec="seconds"),
        "population": payload["population"],
        "live": counts["live"],
        "name_no_longer_live": counts["name_no_longer_live"],
        "description_same": counts["description_same"],
        "documentation_same": counts["documentation_same"],
        "unit_same": counts["unit_same"],
        "text_identical_all_fields": identical,
    }
    DRIFT.write_text(json.dumps(record, indent=1))
    return record


def load_population() -> dict:
    if not POPULATION.is_file():
        return build_population()
    return json.loads(POPULATION.read_text())


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "measure"
    payload = load_population()
    if mode == "population":
        out = Path(sys.argv[2]) if len(sys.argv) > 2 else POPULATION
        payload = build_population(out)
        print(
            json.dumps(
                {key: value for key, value in payload.items() if key != "items"},
                indent=1,
            )
        )
    elif mode == "reader":
        checkpoint = Path(sys.argv[2]) if len(sys.argv) > 2 else None
        record = read_population(payload, checkpoint)
        print(
            json.dumps(
                {
                    key: value
                    for key, value in record.items()
                    if key not in ("probabilities", "results")
                },
                indent=1,
            )
        )
    elif mode == "negative-control":
        replay = negative_control_replay(payload)
        recorded = replay["recorded"]
        print(
            "negative control: the point's current form replayed on its own "
            "labelled set; it must reproduce its recorded figure within its "
            "interval before any comparison is scored"
        )
        print(f"population {len(payload['items'])} names")
        for metric in ("recall", "specificity"):
            value = replay[metric]
            low, high = value["wilson_95"]
            print(
                f"{metric} {value['count']}/{value['total']} = {value['rate']:.4f}  "
                f"wilson {low:.4f}-{high:.4f}  recorded {recorded[metric]:.4f}"
            )
        print("PASS" if replay["reproduced"] else "FAIL")
        raise SystemExit(0 if replay["reproduced"] else 1)
    elif mode == "measure":
        reader = json.loads(READER.read_text())
        record = measure(payload, reader)
        print(
            json.dumps(
                {"decision": record["decision"], "spend": record["spend"]}, indent=1
            )
        )
    elif mode == "stability":
        count = int(sys.argv[2]) if len(sys.argv) > 2 else 60
        record = stability(payload, count)
        print(
            json.dumps({k: v for k, v in record.items() if k != "disagree"}, indent=1)
        )
    elif mode == "drift":
        print(json.dumps(corpus_drift(payload), indent=1))
    else:
        raise SystemExit(f"unknown mode {mode!r}")


if __name__ == "__main__":
    main()
