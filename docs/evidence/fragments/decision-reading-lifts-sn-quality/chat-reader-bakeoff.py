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


def summarize_candidate(module: Any, model: str, alias: str, report: dict) -> dict:
    floor = report["calibration"]["floor"]["chat"]
    ceiling = report["gates"]["detection_floor"]["readers"]["sn-name-reading"][
        "ceiling"
    ]
    reference = json.loads((HERE / "both-readers-calibrated.json").read_text())
    matched_names = set(reference["sample"]["probabilities"])
    probabilities = report["sample"]["probabilities"]
    missing = sorted(matched_names - set(probabilities))
    if missing:
        raise RuntimeError(
            f"candidate lacks {len(missing)} of the reference sample names"
        )
    threshold = report["calibration"]["floor"]["chat"]["threshold"]
    adopted_threshold = reference["sample"]["thresholds"]["decisions"]
    reference_probabilities = reference["sample"]["probabilities"]
    matched = [
        (probabilities[name]["chat"], reference_probabilities[name]["decisions"])
        for name in sorted(matched_names)
    ]
    agreed = sum(
        int((candidate >= threshold) == (adopted >= adopted_threshold))
        for candidate, adopted in matched
    )
    agreement = module.rate(agreed, len(matched))
    distinct_scores = len({candidate for candidate, _ in matched})
    floor_met = (
        floor["real_defects_flagged"]["count"] >= 15
        and floor["non_defects_flagged"]["count"] <= 2
    )
    return {
        "model": model,
        "family": alias,
        "fitted_bar": floor["threshold"],
        "distinct_scores": distinct_scores,
        "detections_at_bar": floor["real_defects_flagged"],
        "false_alarms_at_bar": floor["non_defects_flagged"],
        "best_detections_at_two_or_fewer_false_alarms": ceiling["real_defects"],
        "nc8_agreement": report["nc8"]["agreement"],
        "adopted_reader_agreement_on_314": agreement,
        "spend_usd": report["spend"]["usd"],
        "floor_met": floor_met,
    }


def seed_reference_receipts(source: Path, target: Path, module: Any) -> None:
    """Reuse adopted-reader receipts without repeating paid comparison calls."""
    source_report = module.read_json(source / "measurement.json", {})
    sample = source_report.get("sample", {})
    if (
        sample.get("rules_version") != "3.13"
        or sample.get("question_sha256") != EXPECTED_QUESTION
    ):
        raise RuntimeError("reference receipts do not match rules 3.13 question")
    for filename in (
        "reads-holdout.jsonl",
        "reads-floor.jsonl",
        "reads-nc8.jsonl",
        "disagreement-rules.jsonl",
    ):
        source_path = source / filename
        if not source_path.exists():
            continue
        target_path = target / filename
        existing = module.receipts(target_path)
        for line in source_path.read_text().splitlines():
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
            module.append_receipt(target_path, row)
            existing[key] = row


def seed_matched_sample_receipts(
    work: Path, matched_names: set[str], reference: dict, model: str, module: Any
) -> None:
    source_report = module.read_json(work / "measurement.json", {})
    if source_report:
        sample = source_report.get("sample", {})
        if (
            sample.get("rules_version") != "3.13"
            or sample.get("question_sha256") != EXPECTED_QUESTION
        ):
            raise RuntimeError("candidate receipts do not match rules 3.13 question")
        recorded_model = (
            source_report.get("design", {})
            .get("threshold", {})
            .get("arms", {})
            .get("sn-name-reading", {})
            .get("model")
        )
        if recorded_model != model:
            raise RuntimeError("candidate receipts belong to a different model")
        source_path = work / "reads-sample.jsonl"
        target_path = work / "reads-sample-matched.jsonl"
        existing = module.receipts(target_path)
        if source_path.exists():
            for line in source_path.read_text().splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("reader") != "chat" or row.get("key") not in matched_names:
                    continue
                key = str(row["key"])
                if key in existing:
                    continue
                row["cost"] = 0.0
                row["reused_candidate"] = True
                module.append_receipt(target_path, row)
                existing[key] = row

    reference_probabilities = reference["sample"]["probabilities"]
    target_path = work / "reads-sample-matched.jsonl"
    existing = module.receipts(target_path)
    for name in sorted(matched_names):
        probability = reference_probabilities[name]["decisions"]
        key = "decisions|" + name
        current = existing.get(key, {})
        if current.get("probability") == probability and current.get(
            "reused_reference"
        ):
            continue
        row = {
            "key": key,
            "reader": "decisions",
            "probability": probability,
            "cost": 0.0,
            "error": "",
            "reused_reference": True,
        }
        module.append_receipt(target_path, row)
        existing[key] = row


def receipt_spend(work: Path) -> float:
    total = 0.0
    for path in work.glob("*.jsonl"):
        for line in path.read_text().splitlines():
            if line.strip():
                total += float(json.loads(line).get("cost") or 0.0)
    return round(total, 8)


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
    reference = json.loads((HERE / "both-readers-calibrated.json").read_text())
    matched_names = set(reference["sample"]["probabilities"])
    if len(matched_names) != 314:
        raise RuntimeError(f"expected 314 reference names, found {len(matched_names)}")
    if reference["sample"]["rules_version"] != "3.13":
        raise RuntimeError("reference sample does not use rules 3.13")
    if reference["sample"]["question_sha256"] != EXPECTED_QUESTION:
        raise RuntimeError("reference sample question hash differs")
    if reference["calibration"]["floor"]["population"] != 30:
        raise RuntimeError("floor control population is not 30")
    floor_reference = reference["calibration"]["floor"]["chat"]
    if (
        floor_reference["real_defects_flagged"]["total"] != 17
        or floor_reference["non_defects_flagged"]["total"] != 13
    ):
        raise RuntimeError("floor controls are not 17 defects and 13 conforming names")
    candidates = {args.only: CANDIDATES[args.only]} if args.only else CANDIDATES
    results: list[dict] = []
    for model, alias in candidates.items():
        work = RUN_DIR / alias
        work.mkdir(parents=True, exist_ok=True)
        set_candidate(module, model, work)
        if alias == "anthropic":
            seed_reference_receipts(RUN_DIR / "openai", work, module)
        seed_matched_sample_receipts(work, matched_names, reference, model, module)
        original_sample_rows = module.sample_rows
        original_stage_path = module.stage_path
        original_reads_path = module.reads_path

        def matched_sample_rows():
            from iter_codex.standard_names import name_reading
            from iter_codex.standard_names.audits import live_name_rows

            live = {row["sn_id"]: module.norm_row(row) for row in live_name_rows()}
            absent = sorted(matched_names - set(live))
            if absent:
                raise RuntimeError(
                    f"live matched sample is missing {len(absent)} names"
                )
            if matched_names & set(name_reading.open_edge_case_names()):
                raise RuntimeError("reference sample includes a registered open name")
            design = {
                "seed": reference["sample"]["design"].get("seed"),
                "size": len(matched_names),
                "drawn": reference["sample"]["design"].get("drawn"),
                "reused_from": "the calibrated reference sample",
                "excluded": reference["sample"]["design"]["excluded"],
            }
            return [live[name] for name in sorted(matched_names)], design

        def matched_stage_path(stem: str, original=original_stage_path, work_dir=work):
            return (
                work_dir / "sample-matched.json" if stem == "sample" else original(stem)
            )

        def matched_reads_path(name: str, original=original_reads_path, work_dir=work):
            return (
                work_dir / "reads-sample-matched.jsonl"
                if name == "sample"
                else original(name)
            )

        module.sample_rows = matched_sample_rows
        module.stage_path = matched_stage_path
        module.reads_path = matched_reads_path
        calibration = module.stage_calibrate()
        sample = module.stage_sample()
        nc8 = module.stage_nc8()
        report = module.stage_report()
        summary = summarize_candidate(module, model, alias, report)
        summary["spend_usd"] = receipt_spend(work)
        results.append(summary)
        write_result(results, calibration, sample, nc8)
        module.sample_rows = original_sample_rows
        module.stage_path = original_stage_path
        module.reads_path = original_reads_path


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
        "floor_met": False,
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
        "status": "complete"
        if len(results) == len(CANDIDATES)
        and sum(r["spend_usd"] for r in results) <= 5.0
        else "in-progress",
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
        "floor_population": {
            "total": 30,
            "defects": 17,
            "conforming": 13,
        },
        "calibration_measure": calibration["measure"],
        "fresh_sample": {
            "size": 314,
            "rules_version": "3.13",
            "question_sha256": EXPECTED_QUESTION,
            "source": "the names retained in the calibrated record after excluding six registered names",
        },
        "superseded_320_name_result": {
            "size": 320,
            "agreement": "286/320 for the OpenAI-family candidate",
            "reason": "the earlier draw includes six registered names that receive no verdict; the matched 314-name result supersedes it",
        },
        "spend_accounting": "Candidate 2 reuses candidate 1's adopted-reader call receipts at zero additional cost; total is the sum of unique model-call spend in the candidate measurements.",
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
