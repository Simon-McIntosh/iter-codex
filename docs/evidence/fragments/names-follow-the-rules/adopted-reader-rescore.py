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
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
FRAGMENTS = HERE.parent
SOURCE = FRAGMENTS / "decision-reading-lifts-sn-quality/both-readers-calibrated.py"
OUTPUT = HERE / "adopted-reader-rescore.json"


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
    args = parser.parse_args(argv)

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
