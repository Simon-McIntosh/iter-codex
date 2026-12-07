"""Population and score-map guards for the reader comparison summary."""

from __future__ import annotations

import importlib.util
from pathlib import Path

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
