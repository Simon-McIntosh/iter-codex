"""Population and score-map guards for the reader comparison summary."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

RUNNER = (
    Path(__file__).resolve().parents[2]
    / "docs/evidence/fragments/decision-reading-lifts-sn-quality/chat-reader-bakeoff.py"
)
SPEC = importlib.util.spec_from_file_location("reader_bakeoff", RUNNER)
assert SPEC is not None and SPEC.loader is not None
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


def test_summary_rejects_reader_row_without_flags() -> None:
    with pytest.raises(ValueError, match="lack flags"):
        runner.add_agreement_results(
            [{"reader_key": "adopted"}], ["sample"], ["case"], object()
        )


def test_delivery_rejects_short_calibrated_population() -> None:
    snapshot = {
        "groups": {"sample": ["one"], "floor": ["defect"], "nc8": ["case"]},
        "floor_labels": {"defect": 1},
        "packets": {"sample:one": {}},
        "packet_sha256": {"sample:one": "hash"},
    }
    with pytest.raises(ValueError, match="calibrated population counts differ"):
        runner.validate_delivery_population(snapshot)


def test_delivery_accepts_named_textless_nc8_exclusion() -> None:
    sample = [f"sample-{index}" for index in range(314)]
    floor = [f"floor-{index}" for index in range(30)]
    nc8 = [f"case-{index}" for index in range(23)]
    groups = {"sample": sample, "floor": floor, "nc8": nc8}
    packet_keys = [f"sample:{name}" for name in sample]
    packet_keys += [f"floor:{name}" for name in floor]
    packet_keys += [f"nc8:{name}" for name in nc8]
    snapshot = {
        "groups": groups,
        "floor_labels": {name: int(index < 17) for index, name in enumerate(floor)},
        "calibrated_counts": {"sample": 314, "floor": 30, "nc8": 24},
        "exclusions": [
            {
                "population": "nc8",
                "case_id": "i0020",
                "name": "delta_prime",
                "reason": "no text-bearing source",
            }
        ],
        "packets": dict.fromkeys(packet_keys),
        "packet_sha256": dict.fromkeys(packet_keys, "packet-hash"),
    }
    runner.validate_delivery_population(snapshot)


def test_summary_scores_packet_keyed_floor_flags() -> None:
    labels = {f"floor:defect-{index}": 1 for index in range(17)}
    labels.update({f"floor:control-{index}": 0 for index in range(13)})
    scores = {name: 0.9 if label else 0.1 for name, label in labels.items()}
    flags = {key: value >= 0.5 for key, value in scores.items()}

    detections, alarms, best = runner.score_floor(scores, flags, labels)

    assert (detections, alarms, best) == (17, 0, 17)


def test_agreement_summary_normalizes_sample_and_nc8_keys() -> None:
    metrics = [
        {
            "reader_key": "adopted",
            "flags": {"sample:alpha": True, "nc8:i0009": False},
        },
        {
            "reader_key": "candidate",
            "flags": {"sample:alpha": True, "nc8:i0009": False},
        },
    ]
    module = SimpleNamespace(rate=lambda count, total: {"count": count, "total": total})

    result = runner.add_agreement_results(metrics, ["alpha"], ["i0009"], module)

    assert result[1]["agreement_with_adopted"] == {"count": 1, "total": 1}
    assert result[1]["nc8_agreement"] == {"count": 1, "total": 1}
