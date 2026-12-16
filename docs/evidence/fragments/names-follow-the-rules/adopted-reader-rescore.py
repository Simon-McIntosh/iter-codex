"""Re-score the adopted reader at the live rules version, at its fixed bar.

A ruling that changes the rules text changes the question the whole-rule reader
answers, so the version the reader was scored at no longer matches the version
on disk. This re-reads the labelled detection floor at the live version and
reports what the *configured* bar detects there, without re-fitting it: the bar
is the one the reader has always carried, and the question is the one the rules
file now renders.

Run from a checkout whose environment carries the OpenRouter credentials::

    uv run --no-sync python \\
        docs/evidence/fragments/names-follow-the-rules/adopted-reader-rescore.py
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from runpy import run_path
from typing import Any

HERE = Path(__file__).resolve().parent
FRAGMENTS = HERE.parent
SOURCE = FRAGMENTS / "decision-reading-lifts-sn-quality/both-readers-calibrated.py"
OUTPUT = HERE / "adopted-reader-rescore.json"


def refit(work: Path, output: Path, apply: bool, maximum: int) -> int:
    """Re-read the original calibration labels, fix the bar, then score holdouts."""
    from dotenv import load_dotenv

    from iter_codex.standard_names import name_reading, reader_measurement
    from iter_codex.standard_names.seat_fitting import apply_fit, isolate_population

    load_dotenv(Path(name_reading.__file__).resolve().parents[2] / ".env")
    module, floor_rows, floor_labels, dropped = load_floor()
    original = run_path(str(SOURCE.parent / "final-holdout/final-holdout-score.py"))
    labels = original["earlier_labels"]()
    snapshot = original["load_snapshot"]()
    held_rows, held_labels, quoted, unresolved = module.holdout_population()
    work.mkdir(parents=True, exist_ok=True)
    question = name_reading.whole_rule_question()["breaks"]["instructions"]
    labels, isolation = isolate_population(labels, "name", question, maximum)
    calibration_rows = [module.norm_row(snapshot[row["name"]]) for row in labels]
    calibration_labels = [row["broken"] for row in labels]
    module.write_json(work / "isolation.json", isolation)

    def read_rows(kind, rows):
        path = work / (kind + ".jsonl")
        done = module.receipts(path)

        def one(row):
            probability, cost = name_reading.ask_adopted(row)
            return {"key": row["sn_id"], "probability": probability, "cost": cost}

        pending = [row for row in rows if row["sn_id"] not in done]
        with ThreadPoolExecutor(max_workers=4) as pool:
            for start in range(0, len(pending), 4):
                for receipt in pool.map(one, pending[start : start + 4]):
                    module.append_receipt(path, receipt)
                    done[receipt["key"]] = receipt
                spent = sum(
                    row["cost"]
                    for receipt_file in work.glob("*.jsonl")
                    for row in module.receipts(receipt_file).values()
                )
                print(
                    f"{kind} {len(done)}/{len(rows)} booked USD {spent:.8f}", flush=True
                )
                if spent >= 1.0:
                    raise RuntimeError("whole-rule fitting ceiling USD 1 reached")
        if any(done[row["sn_id"]]["probability"] is None for row in rows):
            raise RuntimeError("incomplete fitting observations")
        return tuple(done[row["sn_id"]]["probability"] for row in rows), sum(
            row["cost"] for row in done.values()
        )

    probabilities, cost = read_rows("calibration", calibration_rows)
    import numpy as np

    bar = reader_measurement._select_threshold(
        np.array(calibration_labels), np.array(probabilities)
    )
    if bar is None:
        raise RuntimeError("no fitted whole-rule threshold")
    module.write_json(work / "threshold.json", {"threshold": bar})
    held_probabilities, held_cost = read_rows("validation", held_rows)
    floor_probabilities, floor_cost = read_rows("floor", floor_rows)
    held = reader_measurement._rates(
        np.array(held_labels), np.array(held_probabilities) >= bar
    )
    floor = module.floor_report(bar, floor_probabilities, floor_labels)
    record = {
        "seat": name_reading.ADOPTED_SEAT,
        "model": name_reading.ADOPTED_MODEL,
        "rules_version": name_reading.rules_version(),
        "question_sha256": hashlib.sha256(question.encode()).hexdigest(),
        "threshold": bar,
        "calibration_names": [row["name"] for row in labels],
        "calibration_labels": calibration_labels,
        "calibration_count": len(labels),
        "isolation": isolation,
        "validation_count": len(held_rows),
        "validation": held,
        "balanced_accuracy": (held["recall"]["rate"] + held["specificity"]["rate"]) / 2,
        "floor": floor,
        "dropped": {"floor": dropped, "quoted": quoted, "unresolved": unresolved},
        "spend_usd": cost + held_cost + floor_cost,
    }
    record["forward"] = {
        key: record[key] for key in ("rules_version", "question_sha256", "threshold")
    }
    module.write_json(output, record)
    print(json.dumps(record, indent=1))
    if not floor["floor_met"]:
        raise RuntimeError("the refitted whole-rule reader misses its detection floor")
    if apply:
        apply_fit(
            section=name_reading.ADOPTED_SEAT,
            source=Path(name_reading.__file__),
            symbol="WHOLE_RULE_SEAT",
            threshold=bar,
            rules_version=record["rules_version"],
            question_sha256=record["question_sha256"],
            threshold_constant="ADOPTED_THRESHOLD",
        )
    return 0


def load_floor() -> tuple[Any, list[dict], list[int], list[str]]:
    spec = importlib.util.spec_from_file_location("reader_measurement", SOURCE)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {SOURCE}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    os.environ.setdefault(
        "BOTH_READERS_WORK", str(HERE / ".adopted-reader-rescore-work")
    )
    rows, labels, dropped = module.floor_population()
    return module, rows, labels, dropped


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint", type=Path, default=HERE / ".rescore-reads.jsonl"
    )
    parser.add_argument("--refit", action="store_true")
    parser.add_argument("--work", type=Path)
    parser.add_argument(
        "--out", type=Path, default=HERE / "whole-rule-fit-results.json"
    )
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--max-exclusions", type=int, default=5)
    args = parser.parse_args(argv)
    if args.refit:
        if args.work is None:
            parser.error("--refit needs --work for fresh reading receipts")
        return refit(args.work, args.out, args.apply, args.max_exclusions)

    from iter_codex.standard_names import name_reading

    module, rows, labels, dropped = load_floor()
    version = name_reading.rules_version()
    bar = name_reading.adopted_threshold()
    question = name_reading.whole_rule_question()
    sha = hashlib.sha256(question["breaks"]["instructions"].encode("utf-8")).hexdigest()

    read = name_reading.build_adopted_read(rows, workers=8, checkpoint=args.checkpoint)
    flagged = {state.sn_id: state.result == "breaks_a_rule" for state in read.states}
    positives = [
        row["sn_id"] for row, label in zip(rows, labels, strict=True) if label == 1
    ]
    negatives = [
        row["sn_id"] for row, label in zip(rows, labels, strict=True) if label == 0
    ]
    detected = [name for name in positives if flagged.get(name)]
    alarms = [name for name in negatives if flagged.get(name)]

    record = {
        "status": "complete",
        "reader": name_reading.ADOPTED_MODEL,
        "rules_version": version,
        "question_sha256": sha,
        "threshold": bar,
        "threshold_fixed_on": (
            "the bar this reader carries, unchanged; this reading asks the"
            " live rules question of the labelled floor at that bar rather than"
            " fitting a new one"
        ),
        "population": {
            "name": "the labelled detection floor",
            "source": str(
                FRAGMENTS
                / "sn-case-file-generation/incumbent-failures-under-codified-rules.json"
            ),
            "real_defects": len(positives),
            "conforming": len(negatives),
            "dropped": dropped,
        },
        "forward": {
            "rules_version": version,
            "question_sha256": sha,
            "threshold": bar,
            "detected": {
                "count": len(detected),
                "of": len(positives),
                "names": detected,
            },
            "false_alarms": {
                "count": len(alarms),
                "of": len(negatives),
                "names": alarms,
            },
            "floor_met": bool(
                len(detected) >= module.DETECTION_FLOOR[0]
                and len(alarms) <= module.FALSE_ALARM_CEILING[0]
            ),
            "floor": {
                "detection_at_least": module.DETECTION_FLOOR[0],
                "false_alarms_at_most": module.FALSE_ALARM_CEILING[0],
            },
        },
        "spend_usd": round(read.usd, 8),
    }
    OUTPUT.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    forward = record["forward"]
    print(
        f"rules {version} bar {bar}: detected {forward['detected']['count']}"
        f"/{forward['detected']['of']}, false alarms"
        f" {forward['false_alarms']['count']}/{forward['false_alarms']['of']},"
        f" floor met {forward['floor_met']}, spend ${record['spend_usd']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
