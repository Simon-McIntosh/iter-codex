"""Fit and score the chat seat's chosen model at the live rules version.

The bake-off measured candidate readers at rules 3.13 and fitted a bar for
each on the labelled holdout. The rules then moved to 3.16, so a bar fitted at
3.13 answers a different question and cannot be carried forward. This script
refits the bar on the final holdout at the live version, scores the floor
controls, the 314-name sample and the NC-8 cases, and writes the record the
seat is configured from.

The adopted whole-rule reader's verdicts were read at 3.16 by an earlier run
and reused here at zero cost: only the chat seat's model changed, so only its
calls are repeated.

Run from a checkout whose environment carries the OpenRouter credentials::

    CHAT_SEAT_WORK=<run work dir> uv run --no-sync python \
        docs/evidence/fragments/decision-reading-lifts-sn-quality/chat-seat-moved.py
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import os
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "both-readers-calibrated.py"
BAKEOFF = HERE / "chat-reader-bakeoff.json"
PRIOR = HERE / "both-readers-calibrated.json"
OUTPUT = HERE / "chat-seat-moved.json"

EXPECTED_RULES_VERSION = "3.16"
EXPECTED_QUESTION = "7859329265ff7a138a3c1f40cb12d3a50d01e90ab83edf4f64fe9fc6b1a89eca"
SPEND_CEILING = 5.0

#: The rules-3.16 readings the adopted reader already gave, one file per
#: population. Its verdicts are reused as the comparison arm.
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
WORK = Path(os.environ.get("CHAT_SEAT_WORK", "/tmp/chat-seat-moved"))


def load_measurement() -> Any:
    spec = importlib.util.spec_from_file_location("reader_measurement_source", SOURCE)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {SOURCE}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def set_model(module: Any, model: str) -> None:
    """Point the harness's chat reader at the seat's configured model."""
    module.WORK = WORK
    module.REPORT = WORK / "measurement.json"
    module.SPEND_CEILING = SPEND_CEILING

    async def read_whole(row: dict) -> tuple[float | None, float, str]:
        from iter_codex.discovery.base.llm import acall_llm_structured
        from iter_codex.standard_names import name_reading

        try:
            result = await acall_llm_structured(
                model,
                [
                    {"role": "system", "content": module.whole_prompt()},
                    {"role": "user", "content": name_reading.record_text(row)},
                ],
                module.whole_model(),
                max_tokens=2000,
                temperature=0.0,
                service="standard-names",
                max_retries=2,
            )
            return float(result.parsed.breaks), float(result.cost or 0.0), ""
        except Exception as exc:  # noqa: BLE001 - a refusal is a recorded outcome
            return None, 0.0, (type(exc).__name__ + ": " + str(exc))[:400]

    async def read_rule(row: dict, rule_id: str) -> tuple[float | None, float, str]:
        from iter_codex.discovery.base.llm import acall_llm_structured
        from iter_codex.standard_names import name_reading

        try:
            result = await acall_llm_structured(
                model,
                [
                    {"role": "system", "content": module.rule_prompt(rule_id)},
                    {"role": "user", "content": name_reading.record_text(row)},
                ],
                module.rule_model(),
                max_tokens=2000,
                temperature=0.0,
                service="standard-names",
                max_retries=2,
            )
            return float(result.parsed.noul), float(result.cost or 0.0), ""
        except Exception as exc:  # noqa: BLE001
            return None, 0.0, (type(exc).__name__ + ": " + str(exc))[:400]

    module.chat_whole = read_whole
    module.chat_rule = read_rule


def seed_reference_receipts(module: Any) -> None:
    """Copy the adopted reader's rules-3.16 verdicts into each population file."""
    record = json.loads((REFERENCE_WORK / "calibration-3.16.json").read_text())
    if record["rules_version"] != EXPECTED_RULES_VERSION:
        raise RuntimeError("reference receipts are not at the live rules version")
    if record["question_sha256"] != EXPECTED_QUESTION:
        raise RuntimeError("reference receipts answer a different question")
    copied = 0
    for population in ("holdout", "floor", "sample", "nc8"):
        source = REFERENCE_WORK / f"reads-{population}-3.16.jsonl"
        target = module.reads_path(population)
        existing = module.receipts(target)
        for line in source.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("reader") != "decisions":
                continue
            key = str(row.get("key"))
            if key in existing:
                continue
            row["cost"] = 0.0
            row["reused_reference"] = True
            module.append_receipt(target, row)
            existing[key] = row
            copied += 1
    held = {
        population: sum(
            1
            for row in module.receipts(module.reads_path(population)).values()
            if row.get("reader") == "decisions"
        )
        for population in ("holdout", "floor", "sample", "nc8")
    }
    empty = sorted(name for name, count in held.items() if not count)
    if empty:
        raise RuntimeError(
            "adopted reader receipts are missing for: " + ", ".join(empty)
        )
    module.log(
        f"reference: {copied} rules-3.16 adopted verdicts copied, "
        f"{sum(held.values())} held"
    )


def sample_population(module: Any, project: dict) -> tuple[list[dict], dict[str, Any]]:
    """The 314 names the modelled sample scored, resolved as live rows."""
    from iter_codex.standard_names import name_reading
    from iter_codex.standard_names.audits import live_name_rows

    names = set(project["sample"]["probabilities"])
    live = {row["sn_id"]: module.norm_row(row) for row in live_name_rows()}
    missing = sorted(names - set(live))
    if missing:
        raise RuntimeError(f"live sample is missing {len(missing)} names")
    if names & set(name_reading.open_edge_case_names()):
        raise RuntimeError("the sample includes a registered open name")
    design = dict(project["sample"]["design"])
    design["reused_from"] = "the calibrated reference sample"
    return [live[name] for name in sorted(names)], design


def score_sample(
    module: Any,
    threshold: float,
    adopted_threshold: float,
    rows: list[dict],
    design: dict,
) -> dict:
    done = asyncio.run(module.read_population("sample", rows))
    chat = module.arm_values(rows, done)
    decisions = module.arm_values(rows, done, "decisions|")
    scored = [
        i
        for i, (a, b) in enumerate(zip(chat, decisions, strict=True))
        if a is not None and b is not None
    ]
    names = [rows[i]["sn_id"] for i in scored]

    def flag(value: float | None, bar: float) -> int | None:
        return None if value is None else int(value >= bar)

    chat_flags = [flag(chat[i], threshold) for i in scored]
    adopted_flags = [flag(decisions[i], adopted_threshold) for i in scored]
    agree = sum(1 for a, b in zip(chat_flags, adopted_flags, strict=True) if a == b)
    disagreements = [
        names[i]
        for i, (a, b) in enumerate(zip(chat_flags, adopted_flags, strict=True))
        if a != b
    ]
    return {
        "design": design,
        "scored": len(scored),
        "refusals": {
            "chat": sum(1 for value in chat if value is None),
            "adopted": sum(1 for value in decisions if value is None),
        },
        "thresholds": {"chat": threshold, "adopted": adopted_threshold},
        "agreement_with_adopted": module.rate(agree, len(names)),
        "disagreement_names": disagreements,
        "break_share": module.rate(
            sum(1 for value in chat_flags if value == 1), len(scored)
        ),
        "distinct_scores": len({value for value in chat if value is not None}),
        "spend_usd": round(module.spend_of(done), 8),
        "probabilities": {
            rows[i]["sn_id"]: {"chat": chat[i], "adopted": decisions[i]} for i in scored
        },
    }


def score_nc8(module: Any) -> dict:
    record = module.stage_nc8()
    return {
        "rule": record["rule"],
        "attribution_threshold": record["attribution_threshold"],
        "cases": [
            {
                "id": case["id"],
                "name": case["name"],
                "chat": case["chat"],
                "adopted": case["decisions"],
                "chat_attributes": case["chat_attributes_nc8"],
                "adopted_attributes": case["decisions_attributes_nc8"],
                "agree": case["agree"],
            }
            for case in record["cases"]
        ],
        "agreement": record["agreement"],
        "chat_attributes": record["chat_attributes"],
        "adopted_attributes": record["decisions_attributes"],
        "spend_usd": record["spend_usd"],
    }


def bakeoff_reading(model: str) -> dict:
    """The bake-off's reading for this model, at the version it was taken."""
    record = json.loads(BAKEOFF.read_text())
    for reader in record["readers"]:
        if reader["model"] == model:
            return {
                "source": BAKEOFF.name,
                "rules_version": record["rules_version"],
                "question_sha256": record["question_sha256"],
                "bar": reader["bar"],
                "detections": reader["detections"],
                "false_alarms": reader["false_alarms"],
                "agreement_with_adopted": reader["agreement_with_adopted"],
                "nc8_agreement": reader["nc8_agreement"],
            }
    raise RuntimeError(f"the bake-off holds no reading for {model}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--allow-bar-change", action="store_true")
    args = parser.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)

    from iter_codex.standard_names import name_reading

    prior = json.loads(PRIOR.read_text())
    seat = name_reading.chat_seat()
    model = seat.model
    if name_reading.rules_version() != EXPECTED_RULES_VERSION:
        raise RuntimeError("the rules file has moved from the fitted version")
    module = load_measurement()
    if module.question_digest() != EXPECTED_QUESTION:
        raise RuntimeError("the question has moved from the fitted version")
    set_model(module, model)
    seed_reference_receipts(module)

    calibration = module.stage_calibrate()
    threshold = calibration["chat_threshold"]
    if threshold != seat.threshold and not args.allow_bar_change:
        raise RuntimeError(
            f"the fitted bar {threshold!r} differs from the seat's "
            f"{seat.threshold!r}; update the seat and re-run"
        )

    floor = calibration["floor"]["chat"]
    rows, design = sample_population(module, prior)
    sample = score_sample(
        module, threshold, name_reading.ADOPTED_THRESHOLD, rows, design
    )
    nc8 = score_nc8(module)
    spend = round(calibration["spend_usd"] + sample["spend_usd"] + nc8["spend_usd"], 8)
    gates = {
        "detection_at_least_13_of_17": floor["real_defects_flagged"]["count"] >= 13,
        "false_alarms_at_most_1_of_13": floor["non_defects_flagged"]["count"] <= 1,
    }
    record = {
        "status": "complete" if all(gates.values()) else "gate-not-met",
        "seat": name_reading.MODEL_SEAT,
        "model": model,
        "rules_version": calibration["rules_version"],
        "question_sha256": calibration["question_sha256"],
        "fitted_bar": threshold,
        "bar_fitted_on": {
            "population": "the final holdout's adjudicated reference labels",
            "size": calibration["labelled_size"],
            "positives": calibration["positives"],
            "excluded": {
                "quoted_in_the_rules_text": calibration[
                    "dropped_for_quoting_in_rules_text"
                ],
                "no_longer_a_live_spelling": calibration[
                    "dropped_for_no_longer_resolving"
                ],
            },
            "criterion": "maximise recall with false alarms at no more than ten "
            "percent; ties to fewer false alarms, then the larger bar",
        },
        "floor": {
            "population": calibration["floor"]["population"],
            "defects": 17,
            "conforming": 13,
            "at_bar": floor,
        },
        "sample": sample,
        "nc8": nc8,
        "gates": gates,
        "bakeoff_at_3_13": bakeoff_reading(model),
        "prior_chat_reading_at_3_16": {
            "source": PRIOR.name,
            "model": prior["design"]["threshold"]["arms"]["sn-name-reading"]["model"],
            "bar": prior["sample"]["thresholds"]["chat_calibrated"],
            "floor": prior["calibration"]["floor"]["chat"],
            "agreement_with_adopted": prior["sample"]["agreement"][
                "chat_calibrated_vs_decisions"
            ]["agree"],
            "nc8_agreement": prior["nc8"]["agreement"],
        },
        "spend": {
            "usd": spend,
            "ceiling_usd": SPEND_CEILING,
            "reused_reference_verdicts": True,
        },
        "work_dir": str(WORK),
    }
    module.write_json(OUTPUT, record)
    module.log(
        f"chat seat: {model} at bar {threshold} → floor "
        f"{floor['real_defects_flagged']['count']}/17, "
        f"{floor['non_defects_flagged']['count']}/13; sample "
        f"{sample['agreement_with_adopted']['count']}/{sample['scored']}; "
        f"nc8 {nc8['agreement']['count']}/{nc8['agreement']['total']}; "
        f"spend ${spend}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
