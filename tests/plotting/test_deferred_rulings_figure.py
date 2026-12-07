"""The deferred-rulings figure counts the records it reads and says so."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = (
    ROOT / "docs/figures/names-follow-the-rules/names-follow-the-rules-s7/repairs.py"
)
EVIDENCE = ROOT / "docs/evidence/fragments/names-follow-the-rules"


def load_repairs():
    spec = importlib.util.spec_from_file_location("deferred_rulings_repairs", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def records():
    return (
        json.loads((EVIDENCE / "deferred-rulings.json").read_text()),
        json.loads((EVIDENCE / "deferred-rulings-settlement.json").read_text()),
    )


def test_the_left_panel_counts_every_name_in_scope():
    repairs = load_repairs()
    record, _ = records()
    names = repairs.disposition_counts(record)
    assert sum(names.values()) == len(record["rows"]) == 170
    assert names["keep"] == sum(
        1 for row in record["rows"] if row["disposition"] == "keep"
    )
    assert names["unclear for the lead"] == sum(
        1 for row in record["rows"] if row["disposition"] == "unclear"
    )
    assert names["repair, ruled or landed"] == sum(
        1 for row in record["rows"] if row["disposition"] in ("repair", "repair_landed")
    )


def test_the_right_panel_splits_the_repair_bar_by_outcome():
    repairs = load_repairs()
    record, settlement = records()
    outcomes = repairs.outcome_counts(record, settlement)
    assert outcomes == {
        "accepted this round": 6,
        "retired earlier": 4,
        "terminal": 2,
        "refused": 7,
    }
    assert (
        sum(outcomes.values())
        == repairs.disposition_counts(record)["repair, ruled or landed"]
    )


def test_an_outcome_that_names_no_repair_ruling_is_refused():
    repairs = load_repairs()
    record, settlement = records()
    settlement["not_a_deferred_name"] = {"outcome": "accepted"}
    with pytest.raises(SystemExit):
        repairs.outcome_counts(record, settlement)


def test_a_repair_ruling_left_without_a_settlement_is_refused():
    repairs = load_repairs()
    record, settlement = records()
    settlement.pop("spectral_etendue_of_soft_xray_detector")
    with pytest.raises(SystemExit):
        repairs.outcome_counts(record, settlement)


def test_the_panels_and_the_footnote_name_the_quantities_they_count():
    repairs = load_repairs()
    record, settlement = records()
    figure = repairs.draw(record, settlement)
    try:
        left, right = figure.axes
        assert left.get_title(loc="left") == "The 170 names in scope, by disposition"
        assert right.get_title(loc="left") == (
            "The 19 repair-related dispositions:\n"
            "9 repair rulings and 10 already landed"
        )
        assert [tick.get_text() for tick in left.get_yticklabels()] == [
            "keep",
            "unclear for the lead",
            "repair, ruled or landed",
        ]
        assert [tick.get_text() for tick in right.get_yticklabels()] == [
            "accepted this round",
            "retired earlier",
            "terminal",
            "refused",
        ]
        footnote = " ".join(text.get_text() for text in figure.texts)
        assert "repair, ruled or landed" in footnote
        assert "9 repair rulings" in footnote
        assert "10 names whose repair had already landed" in footnote
    finally:
        plt.close(figure)
