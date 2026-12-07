"""Measure configured non-local whole-rule readers on the calibrated populations."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "both-readers-calibrated.py"
EXPECTED_QUESTION = "f29fe9443d732605d5860c3b642e613861ebd2ced687927053b3ef695e5f6d85"
CANDIDATES = {
    "openrouter/openai/gpt-6-luna": "openai",
    "openrouter/anthropic/claude-sonnet-5.5": "anthropic",
}
OUTPUT = HERE / "chat-reader-bakeoff.json"
HTML = HERE / "chat-reader-bakeoff.html"
RUN_DIR = Path(os.environ.get("BAKEOFF_RUN_DIR", "/tmp"))


def load_measurement():
    spec = importlib.util.spec_from_file_location("reader_measurement_source", SOURCE)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {SOURCE}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def set_candidate(module: Any, model: str, work: Path) -> None:
    module.WORK = work
    module.REPORT = work / "measurement.json"
    module.SPEND_CEILING = 5.0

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
        except Exception as exc:  # noqa: BLE001 - record provider refusals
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
        except Exception as exc:  # noqa: BLE001 - record provider refusals
            return None, 0.0, (type(exc).__name__ + ": " + str(exc))[:400]

    module.chat_whole = read_whole
    module.chat_rule = read_rule
    import iter_codex.settings as settings

    original_get_model = settings.get_model

    def candidate_get_model(section: str) -> str:
        if section == "sn-name-reading":
            return model
        return original_get_model(section)

    settings.get_model = candidate_get_model


def summarize_candidate(model: str, alias: str, report: dict) -> dict:
    floor = report["calibration"]["floor"]["chat"]
    ceiling = report["gates"]["detection_floor"]["readers"]["sn-name-reading"][
        "ceiling"
    ]
    agreement = report["sample"]["agreement"]["chat_calibrated_vs_decisions"]["agree"]
    return {
        "model": model,
        "family": alias,
        "fitted_bar": floor["threshold"],
        "distinct_scores": report["negative_control"]["distinct_scores"],
        "detections_at_bar": floor["real_defects_flagged"],
        "false_alarms_at_bar": floor["non_defects_flagged"],
        "best_detections_at_two_or_fewer_false_alarms": ceiling["real_defects_flagged"],
        "nc8_agreement": report["nc8"]["agreement"],
        "adopted_reader_agreement_on_314": agreement,
        "spend_usd": report["spend"]["usd"],
        "measurement_status": report["status"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=list(CANDIDATES))
    args = parser.parse_args()
    module = load_measurement()
    from iter_codex.standard_names import name_reading

    if name_reading.rules_version() != "3.13":
        raise RuntimeError(f"expected rules 3.13, found {name_reading.rules_version()}")
    if module.question_digest() != EXPECTED_QUESTION:
        raise RuntimeError("question hash differs from the calibrated record")
    candidates = {args.only: CANDIDATES[args.only]} if args.only else CANDIDATES
    results: list[dict] = []
    for model, alias in candidates.items():
        work = RUN_DIR / alias
        work.mkdir(parents=True, exist_ok=True)
        set_candidate(module, model, work)
        calibration = module.stage_calibrate()
        sample = module.stage_sample()
        nc8 = module.stage_nc8()
        report = module.stage_report()
        results.append(summarize_candidate(model, alias, report))
        write_result(results, calibration, sample, nc8)


def write_result(
    results: list[dict], calibration: dict, sample: dict, nc8: dict
) -> None:
    prior = json.loads((HERE / "both-readers-calibrated.json").read_text())
    reference = {
        "model": "local/deepseek-v4.1-flash",
        "family": "deepseek (reference)",
        "fitted_bar": prior["sample"]["thresholds"]["chat_calibrated"],
        "distinct_scores": prior["negative_control"]["distinct_scores"],
        "detections_at_bar": prior["calibration"]["floor"]["chat"][
            "real_defects_flagged"
        ],
        "false_alarms_at_bar": prior["calibration"]["floor"]["chat"][
            "non_defects_flagged"
        ],
        "best_detections_at_two_or_fewer_false_alarms": prior["gates"][
            "detection_floor"
        ]["readers"]["sn-name-reading"]["ceiling"]["real_defects"],
        "nc8_agreement": prior["nc8"]["agreement"],
        "adopted_reader_agreement_on_314": prior["sample"]["agreement"][
            "chat_calibrated_vs_decisions"
        ]["agree"],
        "spend_usd": prior["spend"]["usd"],
        "measurement_status": "calibrated reference reading",
    }
    total = sum(row["spend_usd"] for row in results)
    eligible = [
        row
        for row in results
        if row["detections_at_bar"]["count"] >= 15
        and row["false_alarms_at_bar"]["count"] <= 2
    ]
    best = (
        max(eligible, key=lambda row: row["adopted_reader_agreement_on_314"]["count"])
        if eligible
        else None
    )
    payload = {
        "status": "complete" if len(results) == len(CANDIDATES) else "in-progress",
        "rules_version": "3.13",
        "question_sha256": EXPECTED_QUESTION,
        "populations": {
            "floor_controls": 30,
            "real_defects": 17,
            "conforming": 13,
            "nc8_cases": 24,
            "fresh_names": 314,
        },
        "candidates": [reference, *results],
        "total_candidate_spend_usd": round(total, 8),
        "spend_ceiling_usd": 5.0,
        "best_candidate": best["model"] if best else None,
        "decision": best["model"]
        if best
        else "No measured candidate meets the detection floor.",
        "calibration_measure": calibration["measure"],
        "sample_design": sample["design"],
        "nc8_design": {
            "rule": nc8["rule"],
            "attribution_threshold": nc8["attribution_threshold"],
        },
    }
    OUTPUT.write_text(json.dumps(payload, indent=2) + "\n")
    rows = []
    for row in payload["candidates"]:
        det = row["detections_at_bar"]["count"]
        alarms = row["false_alarms_at_bar"]["count"]
        n8 = row["nc8_agreement"]
        agree = row["adopted_reader_agreement_on_314"]
        interval = "–".join(f"{100 * x:.1f}%" for x in agree["wilson_95"])
        rows.append(
            f"<tr><td>{row['family']}</td><td><code>{row['model']}</code></td><td>{row['fitted_bar']}</td><td>{row['distinct_scores']}</td><td>{det}/17</td><td>{alarms}/13</td><td>{row['best_detections_at_two_or_fewer_false_alarms']['count']}/17</td><td>{n8['count']}/24</td><td>{agree['count']}/314 ({interval})</td><td>${row['spend_usd']:.4f}</td></tr>"
        )
    heading = "Best candidate: " + (best["model"] if best else "none meets the floor")
    HTML.write_text(
        "<!doctype html><html lang='en'><meta charset='utf-8'><title>Second name-reader bake-off</title>"
        "<h1>Second name-reader bake-off</h1><p>Rules 3.13; question SHA-256 "
        + EXPECTED_QUESTION
        + ". Candidate spend $"
        + f"{total:.4f}"
        + " of $5.00.</p><p>"
        + heading
        + "</p><table><thead><tr><th>Family</th><th>Model</th><th>Fitted bar</th><th>Distinct scores</th><th>Detections</th><th>False alarms</th><th>Best ≤2 alarms</th><th>NC-8 agreement</th><th>Agreement on 314 [Wilson 95%]</th><th>Spend</th></tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table></html>\n"
    )


if __name__ == "__main__":
    main()
