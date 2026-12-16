"""Collect the repeated readings of the source-text seat at its fitted bar.

The decisions endpoint does not return the same probability twice, so the bar
is fitted once — on the calibration half alone, by ``contradiction-fit.py`` —
and the held-out half is then read again at that same bar. Every reading in
this record is at the fitted bar: the per-read refit of the calibration half is
kept in each file under ``refit_on_calibration_this_read`` and is never used to
judge the held-out half.

Usage: ``uv run python contradiction-fit-readings.py``. Writes
``contradiction-fit-readings.json`` beside this file.
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIT = HERE / "contradiction-fit-results.json"
READINGS = [HERE / f"contradiction-fit-reading{n}.json" for n in (2, 3, 4, 5)]
OUT = HERE / "contradiction-fit-readings.json"
STRATA = ("contradictory", "sound", "sound-unit-restated", "sound-line-integrated")


def read(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload["bar_source"] not in {"fitted_here", "given"}:
        raise SystemExit(f"{path}: unknown bar provenance {payload['bar_source']!r}")
    rows = payload["rows"]
    by_stratum: dict[str, dict] = {}
    for stratum in STRATA:
        held_out = [
            row
            for row in rows
            if row["split"] == "validation" and row["stratum"] == stratum
        ]
        above = [row for row in held_out if row["probability"] >= payload["bar"]]
        by_stratum[stratum] = {"held_out": len(held_out), "at_or_above_bar": len(above)}
    validation = payload["validation_at_bar"]
    return {
        "file": path.name,
        "bar": payload["bar"],
        "bar_source": payload["bar_source"],
        "question_sha256": payload["question_sha256"],
        "refit_on_calibration_this_read": (
            payload.get("fitted_on_calibration")
            or payload.get("refit_on_calibration_this_read")
        )["bar"],
        "held_out": {
            "recall": validation["recall"],
            "recall_interval": validation["recall_interval"],
            "false_alarm_rate": validation["false_alarm_rate"],
            "false_alarm_interval": validation["false_alarm_interval"],
            "balanced_accuracy": validation["balanced_accuracy"],
            "caught": validation["caught"],
            "contradictory": validation["contradictory"],
            "false_alarms": validation["false_alarms"],
            "sound": validation["sound"],
        },
        "by_stratum": by_stratum,
        "cost_usd": payload["cost_usd"],
    }


def main() -> None:
    files = [FIT, *READINGS]
    readings = [read(path) for path in files]
    bars = {entry["bar"] for entry in readings}
    digests = {entry["question_sha256"] for entry in readings}
    if len(bars) != 1 or len(digests) != 1:
        raise SystemExit(f"readings disagree on bar {bars} or digest {digests}")
    recalls = sorted(entry["held_out"]["recall"] for entry in readings)
    false_alarms = sorted(entry["held_out"]["false_alarm_rate"] for entry in readings)
    sound = readings[0]["held_out"]["sound"]
    record = {
        "seat": "sn-source-contradiction",
        "bar": bars.pop(),
        "question_sha256": digests.pop(),
        "readings": readings,
        "spread": {
            "readings": len(readings),
            "recall": [recalls[0], recalls[-1]],
            "false_alarm_rate": [false_alarms[0], false_alarms[-1]],
            "false_alarm_bound": round(1 / 20, 4),
            "bound_held_in_every_reading": false_alarms[-1] <= 1 / 20 + 1e-12,
            "sound_held_out": sound,
            "note": (
                "Every reading is the held-out half alone at the one fitted bar. "
                "No bar was moved after a held-out reading and no reading was "
                "refitted; the spread is the reading-to-reading move of the "
                "endpoint on unchanged texts."
            ),
        },
    }
    OUT.write_text(
        json.dumps(record, indent=1, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(record["spread"], indent=1))


if __name__ == "__main__":
    main()
