"""Bind the committed description-reading record to its labels and figures.

The measurement needs the live catalog and paid model calls to rerun, so the
record is its own evidence. These checks hold the record to the labels committed
beside it and to the figures it reports: a rerun that moves the population, an
arm's area or the negative-control verdict reddens here instead of landing
unexamined.
"""

import json
from pathlib import Path

import pytest

FRAGMENT = Path(__file__).resolve().parents[2] / (
    "docs/evidence/fragments/decision-reading-lifts-sn-quality"
)
RECORD = FRAGMENT / "description-reading.json"
LABELS = FRAGMENT / "description-reading-labels.json"

BASELINE = "existing documentation scoring"
AREAS = {
    BASELINE: 0.493,
    "perplexity/pplx-decider-v1.3:free": 0.649,
    "typesafe/jev-1.14": 0.674,
    "google/gemini-decision-1": 0.655,
    "openai/gpt-6-luna-decisions": 0.535,
    "liquid/d1.3-ultra": 0.733,
}


@pytest.fixture(scope="module")
def record() -> dict:
    return json.loads(RECORD.read_text())


@pytest.fixture(scope="module")
def labels() -> list[dict]:
    return json.loads(LABELS.read_text())


def test_population_is_the_committed_labels(record, labels):
    positives = sum(1 for item in labels if item["label"] == 1)
    assert len(labels) == record["population_size"] == 995
    assert positives == record["labels"]["positives"] == 315
    assert len(labels) - positives == record["labels"]["negatives"] == 680


def test_sample_report_counts_the_measured_population(record, labels):
    sample = record["labels"]["sample"]
    assert sample["positives_used"] == sum(1 for item in labels if item["label"] == 1)
    assert sample["negatives_used"] == sum(1 for item in labels if item["label"] == 0)


def test_every_label_cites_the_sheet_it_judged(labels):
    fields = {"source", "sheet", "reader_a", "reader_b", "verdict"}
    for item in labels:
        assert fields <= set(item["provenance"]), item["name"]
        assert item["provenance"]["sheet"].endswith(".json")
        assert item["kind"], item["name"]
        assert (item["label"] == 1) == (
            item["provenance"]["verdict"] == "mismatched"
        ), item["name"]


def test_no_label_came_from_a_model_under_test(record, labels):
    models = list(record["models"])
    for item in labels:
        provenance = json.dumps(item["provenance"])
        for model in models:
            assert model not in provenance, item["name"]


def test_arms_cover_the_baseline_and_every_measured_model(record):
    arms = {row["arm"]: row for row in record["arms"]}
    assert set(arms) == set(record["models"]) | {record["baseline_arm"]}
    for row in arms.values():
        low, high = row["area"]["bootstrap_95"]
        assert low <= row["area"]["value"] <= high
        assert row["scored"] == record["population_size"]
        assert row["refusals"]["count"] == 0


def test_recorded_areas_are_the_measured_areas(record):
    measured = {row["arm"]: round(row["area"]["value"], 3) for row in record["arms"]}
    assert measured == AREAS


def test_negative_control_separates_every_model_but_not_the_baseline(record):
    control = record["negative_control_by_arm"]
    assert set(control) == set(record["models"]) | {record["baseline_arm"]}
    for arm, separation in control.items():
        if arm == BASELINE:
            assert separation["separated"] is False
            assert separation["mean_increase"] < 0.30
            continue
        assert separation["separated"] is True, arm
        assert separation["mean_increase"] >= 0.30, arm
        assert separation["paired_bootstrap_95"][0] > 0.0, arm


def test_best_reader_is_the_highest_model_area(record):
    best = max(
        (row for row in record["arms"] if row["arm"] != BASELINE),
        key=lambda row: row["area"]["value"],
    )
    assert record["best_reader"]["arm"] == best["arm"] == "liquid/d1.3-ultra"


def test_live_read_covers_every_snapshot_name(record):
    live = record["live"]
    assert live["read"] + len(live["refusals"]) == record["snapshot"]["names"]
    assert (live["read"], live["flagged"], live["unflagged"]) == (3149, 718, 2431)
    assert live["flagged_without_a_defect_kind"] == (
        live["by_kind"].get("conforms", 0) + live["by_kind"].get("unknown", 0)
    )
    assert (
        sum(
            count
            for kind, count in live["by_kind"].items()
            if kind not in ("conforms", "unknown")
        )
        == 151
    )


def test_spend_stays_under_its_ceiling(record):
    spend = record["spend"]
    assert spend["ceiling_usd"] == 5.0
    assert spend["total_usd"] <= spend["ceiling_usd"]
    assert round(spend["total_usd"], 3) == round(sum(spend["per_arm"].values()), 3)
    assert spend["per_arm"][BASELINE] == 0.0


def test_the_guard_and_the_suite_gate_are_recorded(record):
    assert record["negative_control"]["refused"] is True
    assert record["negative_control"]["named_arm"] in record["models"]
    gate = record["suite_gate"]
    assert gate["revision"]
    assert "passed" in gate["summary"]
