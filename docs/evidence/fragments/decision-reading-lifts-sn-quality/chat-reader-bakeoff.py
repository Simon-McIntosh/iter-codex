"""Measure configured non-local whole-rule readers on the calibrated populations."""

from __future__ import annotations

import argparse
import hashlib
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
    "openrouter/anthropic/claude-haiku-5.5": "anthropic",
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


def matching_receipt(
    path: Path,
    packet_hash: str | None,
    model: str,
    rules_version: str,
    question_hash: str,
) -> dict | None:
    """Find a matching historical receipt even when a later row reused its key."""
    if not path.exists():
        return None
    for line in reversed(path.read_text().splitlines()):
        if not line.strip():
            continue
        try:
            receipt = json.loads(line)
        except json.JSONDecodeError:
            continue
        if (
            receipt.get("packet_sha256") == packet_hash
            and receipt.get("model", model) == model
            and receipt.get("rules_version") == rules_version
            and receipt.get("question_sha256") == question_hash
        ):
            return receipt
    return None


def normalize_packet_keys(
    values: dict[str, Any] | list[str], population: str
) -> dict[str, Any] | list[str]:
    """Normalize population packet keys and labels to bare names or case ids."""
    prefix = f"{population}:"
    if isinstance(values, dict):
        return {
            (key[len(prefix) :] if key.startswith(prefix) else key): value
            for key, value in values.items()
            if key.startswith(prefix) or ":" not in key
        }
    return [key[len(prefix) :] if key.startswith(prefix) else key for key in values]


def score_floor(
    scores: dict[str, float | None],
    flags: dict[str, bool],
    labels: dict[str, int],
) -> tuple[int, int, int]:
    """Score defect detection, false alarms, and the best two-alarm point."""
    floor_scores = normalize_packet_keys(scores, "floor")
    floor_flags = normalize_packet_keys(flags, "floor")
    floor_labels = normalize_packet_keys(labels, "floor")
    missing = set(floor_labels) - set(floor_flags)
    if missing:
        raise ValueError(f"floor flags miss names: {', '.join(sorted(missing))}")
    defects = [name for name, value in floor_labels.items() if value == 1]
    controls = [name for name, value in floor_labels.items() if value == 0]
    detections = sum(floor_flags[name] for name in defects)
    alarms = sum(floor_flags[name] for name in controls)
    thresholds = {value for value in floor_scores.values() if value is not None}
    best = max(
        (
            sum(
                floor_scores[name] is not None and floor_scores[name] >= threshold
                for name in defects
            )
            for threshold in thresholds
            if sum(
                floor_scores[name] is not None and floor_scores[name] >= threshold
                for name in controls
            )
            <= 2
        ),
        default=0,
    )
    return detections, alarms, best


def validate_delivery_population(snapshot: dict) -> None:
    """Refuse to publish a result unless every calibrated population is whole."""
    groups = snapshot["groups"]
    expected = {"sample": 314, "floor": 30, "nc8": 23}
    actual = {name: len(groups[name]) for name in expected}
    if actual != expected:
        raise ValueError(f"calibrated population counts differ: {actual}")
    if snapshot.get("calibrated_counts") != {
        "sample": 314,
        "floor": 30,
        "nc8": 24,
    }:
        raise ValueError("calibrated source counts do not match the record")
    excluded = [row for row in snapshot["exclusions"] if row.get("population") == "nc8"]
    if len(excluded) != 1 or (
        excluded[0].get("case_id"),
        excluded[0].get("name"),
    ) != ("i0020", "delta_prime"):
        raise ValueError("the sole NC-8 exclusion must be delta_prime (i0020)")
    if "text-bearing source" not in excluded[0].get("reason", ""):
        raise ValueError("the delta_prime exclusion must state its missing source")
    labels = snapshot["floor_labels"]
    if set(labels) != set(groups["floor"]):
        raise ValueError("floor labels do not cover the floor population exactly")
    defects = sum(labels[name] == 1 for name in groups["floor"])
    conforming = sum(labels[name] == 0 for name in groups["floor"])
    if (defects, conforming) != (17, 13):
        raise ValueError(
            f"calibrated floor labels differ: {defects} defects, {conforming} controls"
        )
    if set(snapshot["packets"]) != set(snapshot["packet_sha256"]):
        raise ValueError("packet hashes do not cover the complete packet set")


def add_agreement_results(
    metrics: list[dict], sample_names: list[str], nc8_names: list[str], module: Any
) -> list[dict]:
    """Add reference agreements before dropping intermediate score maps."""
    missing = [
        row.get("reader_key", "unknown") for row in metrics if "flags" not in row
    ]
    if missing:
        raise ValueError(f"reader rows lack flags: {', '.join(missing)}")
    adopted = next(row for row in metrics if row["reader_key"] == "adopted")
    adopted_sample_flags = normalize_packet_keys(adopted["flags"], "sample")
    adopted_nc8_flags = normalize_packet_keys(adopted["flags"], "nc8")
    for row in metrics:
        sample_flags = normalize_packet_keys(row["flags"], "sample")
        nc8_flags = normalize_packet_keys(row["flags"], "nc8")
        agrees = sum(
            sample_flags[name] == adopted_sample_flags[name] for name in sample_names
        )
        nc_agrees = sum(
            nc8_flags[name] == adopted_nc8_flags[name] for name in nc8_names
        )
        row["agreement_with_adopted"] = module.rate(agrees, len(sample_names))
        row["nc8_agreement"] = module.rate(nc_agrees, len(nc8_names))
    for row in metrics:
        row.pop("scores", None)
        row.pop("flags", None)
    return metrics


def summarize_smoke_receipts() -> dict:
    """Exercise the shared agreement summary using only hashed smoke receipts."""
    import iter_codex.settings as settings
    from iter_codex.standard_names import name_reading

    module = load_measurement()
    snapshot = json.loads((RUN_DIR / "population-snapshot-smoke.json").read_text())
    model_by_reader = {
        "adopted": name_reading.ADOPTED_MODEL,
        "deepseek": settings.get_model("sn-name-reading"),
        **{alias: model for model, alias in CANDIDATES.items()},
    }
    metrics = []
    for reader_key, model in model_by_reader.items():
        receipts = module.receipts(RUN_DIR / f"{reader_key}-population.jsonl")
        scores: dict[str, float] = {}
        for packet_key, packet_hash in snapshot["packet_sha256"].items():
            receipt_key = (
                packet_key if reader_key == "adopted" else f"{model}|{packet_key}"
            )
            receipt = receipts.get(receipt_key)
            if receipt and receipt.get("packet_sha256") != packet_hash:
                receipt = None
            if receipt is None or receipt.get("probability") is None:
                raise RuntimeError(
                    f"smoke receipt missing for {reader_key}/{packet_key}"
                )
            scores[packet_key] = float(receipt["probability"])
        metrics.append(
            {
                "reader_key": reader_key,
                "scores": scores,
                "flags": {key: value >= 0.5 for key, value in scores.items()},
            }
        )
    add_agreement_results(
        metrics,
        snapshot["groups"]["sample"],
        snapshot["groups"]["nc8"],
        module,
    )
    payload = {
        "status": "complete",
        "source": "stored smoke receipts; no model calls",
        "rules_version": snapshot["rules_version"],
        "question_sha256": snapshot["question_sha256"],
        "rows_summarized": len(metrics),
        "agreements": {
            row["reader_key"]: {
                "sample": row["agreement_with_adopted"],
                "nc8": row["nc8_agreement"],
            }
            for row in metrics
        },
    }
    (RUN_DIR / "summary-smoke.json").write_text(json.dumps(payload, indent=2) + "\n")
    return payload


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


def run_shared_live_population() -> None:
    """Measure every reader against one hashed snapshot of live packets."""
    import argparse
    import asyncio

    import numpy as np

    import iter_codex.settings as settings
    from iter_codex.standard_names import name_reading
    from iter_codex.standard_names.audits import live_name_rows

    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--summary-smoke", action="store_true")
    args = parser.parse_args()
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    module = load_measurement()
    module.WORK = RUN_DIR / "derived"
    if args.summary_smoke:
        summary = summarize_smoke_receipts()
        print(f"SUMMARY_SMOKE_COMPLETE rows={summary['rows_summarized']}", flush=True)
        return
    snapshot_path = RUN_DIR / (
        "population-snapshot-smoke.json" if args.smoke else "population-snapshot.json"
    )
    reference = json.loads((HERE / "both-readers-calibrated.json").read_text())
    if snapshot_path.exists():
        snapshot = json.loads(snapshot_path.read_text())
    else:
        version = name_reading.rules_version()
        question_hash = hashlib.sha256(
            name_reading.whole_rule_question()["breaks"]["instructions"].encode()
        ).hexdigest()
        live = {row["sn_id"]: module.norm_row(row) for row in live_name_rows()}
        sample_names = sorted(set(reference["sample"]["probabilities"]))
        floor_rows, floor_labels = module.floor_population()
        floor_names = [row["sn_id"] for row in floor_rows]
        cases = reference["nc8"]["cases"]
        exclusions = []
        absent_samples = [name for name in sample_names if name not in live]
        absent_floor = [
            (name, label)
            for name, label in zip(floor_names, floor_labels, strict=True)
            if name not in live
        ]
        absent_nc8 = [case for case in cases if case["record"]["sn_id"] not in live]
        exclusions.extend(
            {
                "population": "sample",
                "name": name,
                "reason": "does not resolve in live rows at snapshot time; catalog rename",
            }
            for name in absent_samples
        )
        exclusions.extend(
            {
                "population": "floor",
                "name": name,
                "label": "defect" if label else "conforming",
                "reason": "does not resolve in live rows at snapshot time; catalog rename",
            }
            for name, label in absent_floor
        )
        exclusions.extend(
            {
                "population": "nc8",
                "case_id": case["id"],
                "name": case["record"]["sn_id"],
                "reason": "does not resolve in live rows at snapshot time; catalog rename",
            }
            for case in absent_nc8
        )
        sample_names = [name for name in sample_names if name in live]
        floor_pairs = [
            (name, label)
            for name, label in zip(floor_names, floor_labels, strict=True)
            if name in live
        ]
        cases = [case for case in cases if case["record"]["sn_id"] in live]
        if args.smoke:
            sample_names = sample_names[:5]
            selected_floor = [
                next(pair for pair in floor_pairs if pair[1] == 1),
                next(pair for pair in floor_pairs if pair[1] == 0),
            ]
            cases = cases[:2]
            floor_pairs = selected_floor
        floor_names = [name for name, _ in floor_pairs]
        floor_labels = [label for _, label in floor_pairs]
        sample_keys = [f"sample:{name}" for name in sample_names]
        floor_keys = [f"floor:{name}" for name in floor_names]
        nc8_keys = [f"nc8:{case['id']}" for case in cases]
        groups = {
            "sample": sample_keys,
            "floor": floor_keys,
            "nc8": nc8_keys,
        }
        if args.smoke and (len(sample_keys), len(floor_keys), len(nc8_keys)) != (
            5,
            2,
            2,
        ):
            raise RuntimeError(
                f"smoke populations differ from 5/2/2: "
                f"{len(sample_keys)}/{len(floor_keys)}/{len(nc8_keys)}"
            )
        if args.smoke and sum(floor_labels) != 1:
            raise RuntimeError(
                "floor controls do not contain the expected defect/control split"
            )
        packets = {
            **{
                f"sample:{name}": {**live[name], "_packet_key": f"sample:{name}"}
                for name in sample_names
            },
            **{
                f"floor:{name}": {**live[name], "_packet_key": f"floor:{name}"}
                for name in floor_names
            },
            **{
                f"nc8:{case['id']}": {
                    **live[case["record"]["sn_id"]],
                    "_packet_key": f"nc8:{case['id']}",
                }
                for case in cases
            },
        }
        hashes = {
            name: hashlib.sha256(
                name_reading.record_text(packet).encode("utf-8")
            ).hexdigest()
            for name, packet in packets.items()
        }
        snapshot = {
            "rules_version": version,
            "question_sha256": question_hash,
            "groups": groups,
            "floor_labels": dict(zip(floor_keys, floor_labels, strict=True)),
            "packets": packets,
            "packet_sha256": hashes,
            "exclusions": exclusions,
            "nc8_case_source": "committed calibrated record; live packet text",
        }
        snapshot_path.write_text(json.dumps(snapshot, indent=2) + "\n")
    if snapshot["rules_version"] != name_reading.rules_version():
        raise RuntimeError("live rules version changed since the packet snapshot")
    current_hash = hashlib.sha256(
        name_reading.whole_rule_question()["breaks"]["instructions"].encode()
    ).hexdigest()
    if snapshot["question_sha256"] != current_hash:
        raise RuntimeError("live question changed since the packet snapshot")

    packets = snapshot["packets"]
    hashes = snapshot["packet_sha256"]
    original_model_lookup = settings.get_model
    deepseek_model = original_model_lookup("sn-name-reading")
    readers = {
        "adopted": ("adopted whole-rule", None),
        "deepseek": ("deepseek (reference)", deepseek_model),
        **{alias: (alias, model) for model, alias in CANDIDATES.items()},
    }

    async def read_one(
        reader_key: str, model: str | None, row: dict, calibration=False
    ):
        path = (
            RUN_DIR
            / f"{reader_key}-{'calibration' if calibration else 'population'}.jsonl"
        )
        key = str(row.get("_packet_key") or row["sn_id"])
        if model is not None:
            key = model + "|" + key
        done = module.receipts(path)
        receipt_key = key
        packet = hashes.get(row.get("_packet_key") or row["sn_id"])
        if calibration:
            packet = hashlib.sha256(
                json.dumps(row, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest()
        old = done.get(receipt_key)
        if (
            old
            and old.get("packet_sha256") == packet
            and old.get("rules_version") == snapshot["rules_version"]
            and old.get("question_sha256") == snapshot["question_sha256"]
        ):
            return old
        matching = matching_receipt(
            path,
            packet,
            model or name_reading.ADOPTED_MODEL,
            snapshot["rules_version"],
            snapshot["question_sha256"],
        )
        if matching is not None:
            reused = {
                **matching,
                "key": receipt_key,
                "cost": 0.0,
                "reused_packet_hash": True,
            }
            module.append_receipt(path, reused)
            return reused
        if model is None:
            result = await asyncio.to_thread(module.decisions_whole, row)
        else:
            settings.get_model = lambda section, m=model: (
                m if section == "sn-name-reading" else original_model_lookup(section)
            )
            result = await module.chat_whole(row)
        probability, cost, error = result
        receipt = {
            "key": receipt_key,
            "probability": probability,
            "cost": cost,
            "error": error,
            "packet_sha256": packet,
            "rules_version": snapshot["rules_version"],
            "question_sha256": snapshot["question_sha256"],
            "reader": reader_key,
            "model": model or name_reading.ADOPTED_MODEL,
        }
        module.append_receipt(path, receipt)
        return receipt

    async def read_many(
        reader_key: str, model: str | None, rows: list[dict], calibration=False
    ):
        sem = asyncio.Semaphore(8)

        async def bounded(row):
            async with sem:
                return await read_one(reader_key, model, row, calibration)

        values = await asyncio.gather(*(bounded(row) for row in rows))
        return {
            str(row.get("_packet_key") or row["sn_id"]): value
            for row, value in zip(rows, values, strict=True)
        }

    holdout_rows, holdout_labels, _ = (
        module.holdout_population() if not args.smoke else ([], [], [])
    )
    floor_names = normalize_packet_keys(snapshot["groups"]["floor"], "floor")
    floor_labels = normalize_packet_keys(snapshot["floor_labels"], "floor")
    sample_names = normalize_packet_keys(snapshot["groups"]["sample"], "sample")
    nc8_names = normalize_packet_keys(snapshot["groups"]["nc8"], "nc8")
    defects = [name for name, value in floor_labels.items() if value == 1]
    controls = [name for name, value in floor_labels.items() if value == 0]
    all_names = sorted(packets)
    all_rows = [packets[name] for name in all_names]
    metrics = []
    adoption = None

    async def run_all():
        nonlocal adoption
        for reader_key, (label, model) in readers.items():
            calibration = {}
            bar = name_reading.ADOPTED_THRESHOLD
            if model is not None and not args.smoke:
                cal = await read_many(reader_key, model, holdout_rows, calibration=True)
                vals = np.array(
                    [
                        cal[r["sn_id"]]["probability"]
                        if cal[r["sn_id"]]["probability"] is not None
                        else -1.0
                        for r in holdout_rows
                    ]
                )
                from iter_codex.standard_names import reader_measurement

                bar = float(
                    reader_measurement._select_threshold(np.array(holdout_labels), vals)
                )
                calibration = cal
            results = await read_many(reader_key, model, all_rows)
            if any(row.get("error") for row in results.values()):
                raise RuntimeError(
                    f"reader {reader_key} had a refusal or packet-read error"
                )
            if reader_key == "adopted":
                adoption = results
            if args.smoke:
                print(
                    f"SMOKE_READER={reader_key} PACKETS={len(results)} SPEND={sum(float(r.get('cost') or 0) for r in results.values()):.8f}",
                    flush=True,
                )
                continue
            scores = {name: results[name]["probability"] for name in all_names}
            flags = {
                name: scores[name] is not None and scores[name] >= bar
                for name in all_names
            }
            defects = [name for name, value in floor_labels.items() if value == 1]
            controls = [name for name, value in floor_labels.items() if value == 0]
            detections, alarms, best = score_floor(scores, flags, floor_labels)
            population_spend = sum(float(r.get("cost") or 0) for r in results.values())
            sample_results = normalize_packet_keys(results, "sample")
            sample_spend = sum(
                float(sample_results[name].get("cost") or 0) for name in sample_names
            )
            calibration_spend = sum(
                float(r.get("cost") or 0) for r in calibration.values()
            )
            spend = population_spend + calibration_spend
            metrics.append(
                {
                    "reader": label,
                    "reader_key": reader_key,
                    "model": model or name_reading.ADOPTED_MODEL,
                    "bar": bar,
                    "distinct_scores": len(
                        {
                            value
                            for value in normalize_packet_keys(
                                scores, "sample"
                            ).values()
                            if value is not None
                        }
                    ),
                    "detections": module.rate(detections, len(defects)),
                    "false_alarms": module.rate(alarms, len(controls)),
                    "best_detections_at_two_alarms": module.rate(best, len(defects)),
                    "sample_spend_usd": round(sample_spend, 8),
                    "calibration_spend_usd": round(calibration_spend, 8),
                    "cost_per_1000_names_usd": round(
                        sample_spend / len(sample_names) * 1000, 8
                    ),
                    "spend_usd": round(spend, 8),
                    "scores": scores,
                    "flags": flags,
                }
            )

    asyncio.run(run_all())
    if args.smoke:
        spend = sum(
            float(row.get("cost") or 0)
            for key, (label, model) in readers.items()
            for row in module.receipts(RUN_DIR / f"{key}-population.jsonl").values()
        )
        smoke = {
            "status": "complete",
            "rules_version": snapshot["rules_version"],
            "question_sha256": snapshot["question_sha256"],
            "groups": {key: len(value) for key, value in snapshot["groups"].items()},
            "packet_sha256": snapshot["packet_sha256"],
            "exclusions": snapshot["exclusions"],
            "new_spend_usd": round(spend, 8),
        }
        (RUN_DIR / "smoke-results.json").write_text(json.dumps(smoke, indent=2) + "\n")
        print("SMOKE_COMPLETE", flush=True)
        return
    add_agreement_results(metrics, sample_names, nc8_names, module)
    spend_prior = 0.5402469
    spend_current = receipt_spend(RUN_DIR)
    eligible = [
        r
        for r in metrics
        if r["reader_key"] not in ("adopted", "deepseek")
        and r["detections"]["count"] >= 15
        and r["false_alarms"]["count"] <= 2
    ]
    best = (
        max(eligible, key=lambda row: row["agreement_with_adopted"]["count"])
        if eligible
        else None
    )
    sonnet_smoke_spend = 0.2844
    sonnet_smoke_reads = 9
    estimated_catalog_pass = sonnet_smoke_spend / sonnet_smoke_reads * 3140
    out = {
        "status": "complete" if spend_prior + spend_current <= 5 else "blocked",
        "rules_version": snapshot["rules_version"],
        "question_sha256": snapshot["question_sha256"],
        "population": {
            "live_sample": len(sample_names),
            "floor_controls": len(floor_names),
            "defects": len(defects),
            "conforming": len(controls),
            "nc8_cases": len(nc8_names),
            "nc8_calibrated_cases": len(reference["nc8"]["cases"]),
            "nc8_exclusions": [
                row for row in snapshot["exclusions"] if row.get("population") == "nc8"
            ],
            "rebuilt_packets": snapshot.get("rebuilt_packets", []),
            "snapshot_sha256": hashlib.sha256(snapshot_path.read_bytes()).hexdigest(),
            "packet_sha256": hashes,
            "exclusions": snapshot["exclusions"],
        },
        "readers": metrics,
        "sonnet_smoke_cost_note": {
            "model": "openrouter/anthropic/claude-sonnet-5.5",
            "smoke_reads": sonnet_smoke_reads,
            "smoke_spend_usd": sonnet_smoke_spend,
            "cost_per_1000_names_usd": round(
                sonnet_smoke_spend / sonnet_smoke_reads * 1000, 4
            ),
            "estimated_3140_name_pass_usd": round(estimated_catalog_pass, 2),
            "reason": "Haiku is used for the Anthropic candidate because the Sonnet smoke rate projects to about USD 100 per catalog pass.",
        },
        "prior_superseded_spend_usd": spend_prior,
        "current_spend_usd": spend_current,
        "total_spend_usd": round(spend_prior + spend_current, 8),
        "spend_cap_usd": 5.0,
        "best_candidate": best["model"] if best else None,
        "decision": best["model"] if best else "No candidate meets the floor.",
    }
    reference_floor = reference["calibration"]["floor"]["decisions_at_configured"]
    out["section_reference"] = {
        "reader": "calibrated adopted whole-rule reader (reference)",
        "bar": reference_floor["threshold"],
        "detections": reference_floor["real_defects_flagged"],
        "false_alarms": reference_floor["non_defects_flagged"],
        "population": reference["calibration"]["floor"]["population"],
        "nc8_agreement": reference["nc8"]["agreement"],
    }
    validate_delivery_population(snapshot)
    OUTPUT.write_text(json.dumps(out, indent=2) + "\n")
    rows = []
    section_reference = out["section_reference"]
    ref_detections = section_reference["detections"]
    ref_false_alarms = section_reference["false_alarms"]
    ref_nc8 = section_reference["nc8_agreement"]
    rows.append(
        f"<tr><td>calibrated reference</td><td><code>adopted whole-rule</code></td><td>{section_reference['bar']:.4f}</td><td>—</td><td>{ref_detections['count']}/{ref_detections['total']}</td><td>{ref_false_alarms['count']}/{ref_false_alarms['total']}</td><td>{ref_detections['count']}/{ref_detections['total']}</td><td>{ref_nc8['count']}/{ref_nc8['total']} ({100 * ref_nc8['wilson_95'][0]:.1f}–{100 * ref_nc8['wilson_95'][1]:.1f}%)</td><td>—</td><td>—</td><td>${reference['spend']['usd']:.4f} total calibrated record</td></tr>"
    )
    for r in metrics:
        a, n = r["agreement_with_adopted"], r["nc8_agreement"]
        rows.append(
            f"<tr><td>{r['reader']}</td><td><code>{r['model']}</code></td><td>{r['bar']:.4f}</td><td>{r['distinct_scores']}</td><td>{r['detections']['count']}/{r['detections']['total']}</td><td>{r['false_alarms']['count']}/{r['false_alarms']['total']}</td><td>{r['best_detections_at_two_alarms']['count']}/{r['best_detections_at_two_alarms']['total']}</td><td>{n['count']}/{n['total']} ({100 * n['wilson_95'][0]:.1f}–{100 * n['wilson_95'][1]:.1f}%)</td><td>{a['count']}/{a['total']} ({100 * a['wilson_95'][0]:.1f}–{100 * a['wilson_95'][1]:.1f}%)</td><td>${r['cost_per_1000_names_usd']:.2f}</td><td>${r['spend_usd']:.4f}</td></tr>"
        )
    exclusion_items = "".join(
        "<li>"
        + str(item.get("population"))
        + (" (" + str(item["label"]) + ")" if item.get("label") else "")
        + ": <code>"
        + str(item.get("name"))
        + (" / case " + str(item["case_id"]) if item.get("case_id") else "")
        + "</code> — "
        + str(item.get("reason"))
        + "</li>"
        for item in snapshot["exclusions"]
    )
    HTML.write_text(
        "<!doctype html><html lang='en'><meta charset='utf-8'><title>Shared live name-reader bake-off</title><h1>Shared live name-reader bake-off</h1><p>Rules "
        + snapshot["rules_version"]
        + "; question SHA-256 <code>"
        + snapshot["question_sha256"]
        + "</code>. One packet snapshot; per-packet hashes and exclusions with reasons are in the JSON record. NC-8: "
        + str(len(nc8_names))
        + "/"
        + str(len(reference["nc8"]["cases"]))
        + " cases read; delta_prime (case i0020) is excluded because no text-bearing packet source is available. Rebuilt packets: "
        + str(len(snapshot.get("rebuilt_packets", [])))
        + ". Excluded packets: "
        + str(len(snapshot["exclusions"]))
        + ". Sonnet smoke: $0.284 for 9 reads ($31.60 per 1,000 names), projecting to about $99.22 for a 3,140-name pass; Haiku keeps the Anthropic family within the cap. Total spend $"
        + f"{out['total_spend_usd']:.4f}"
        + " of $5.00.</p><p>Best candidate: "
        + (out["best_candidate"] or "none meets the floor")
        + "</p><table><thead><tr><th>Reader</th><th>Model</th><th>Fitted bar</th><th>Distinct sample scores</th><th>Detections</th><th>False alarms</th><th>Best ≤2 alarms</th><th>NC-8 agreement [Wilson 95%]</th><th>Agreement with adopted [Wilson 95%]</th><th>Cost per 1,000 sample names</th><th>Spend</th></tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table><details><summary>Excluded packets ("
        + str(len(snapshot["exclusions"]))
        + ")</summary><ul>"
        + exclusion_items
        + "</ul></details></html>\n"
    )


if __name__ == "__main__":
    run_shared_live_population()
