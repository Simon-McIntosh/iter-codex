"""Offline consistency checks for the recorded DD domain rerun evidence."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

EVIDENCE = (
    Path(__file__).resolve().parents[1]
    / "docs/evidence/fragments/domains-follow-the-physics/dd-path-domain-rerun"
)


@pytest.mark.parametrize("domain_field", ["before", "after"])
def test_coordinator_reading_matches_census_domains(domain_field: str) -> None:
    census = json.loads(EVIDENCE.with_suffix(".json").read_text())
    reading = census["coordinator_hand_reading"]
    assert [row["id"] for row in reading["paths"]] == [
        row["id"] for row in census["sample"]
    ]
    for read, sampled in zip(reading["paths"], census["sample"], strict=True):
        assert read[domain_field] == sampled[domain_field], (
            f"{read['id']} {domain_field} differs from its census sample row"
        )


def test_coordinator_reading_counts_and_verdicts_match_the_sample() -> None:
    census = json.loads(EVIDENCE.with_suffix(".json").read_text())
    reading = census["coordinator_hand_reading"]
    assert reading["reader"] == "coordinator"
    assert reading["read_on"] == "2026-12-05"
    assert reading["sample_seed"] == census["sample_seed"]
    assert reading["snapshot_sha256"] == census["snapshot_sha256"]
    assert reading["rows_read"] == reading["sample_size"] == len(census["sample"]) == 24
    moved = sum(row["before"] != row["after"] for row in census["sample"])
    assert reading["domain_moved"] == reading["acceptable_moves"] == moved == 12
    assert reading["domain_unchanged"] == len(census["sample"]) - moved == 12
    assert reading["wrong_moves"] == 0
    caveats = [
        row for row in reading["paths"] if row["verdict"] == "acceptable_with_caveat"
    ]
    assert len(caveats) == reading["arguable_but_acceptable_moves"] == 1
    assert caveats[0]["id"] == (
        "transport_solver_numerics/derivatives_1d/electrons/"
        "d_drho_tor_norm/density_error_index"
    )
    assert "data_management" in caveats[0]["rationale"]


def test_domainless_outcomes_reconcile_the_domain_census() -> None:
    census = json.loads(EVIDENCE.with_suffix(".json").read_text())
    outcomes = census["known_domainless_outcomes"]
    before = sum(census["domain_counts_before"].values())
    after = sum(census["domain_counts_after"].values())
    assert outcomes["domain_count_before"] == before == 53705
    assert outcomes["domain_count_after"] == after == 53700
    assert outcomes["count"] == len(outcomes["paths"]) == before - after == 5
    assert {row["id"] for row in outcomes["paths"]} == {
        "numerics/ids_properties",
        "transport_solver_numerics/code",
        "transport_solver_numerics/ids_properties",
        "workflow/code",
        "workflow/ids_properties",
    }
    page = EVIDENCE.with_suffix(".html").read_text()
    for row in outcomes["paths"]:
        assert row["before"] == "computational_workflow"
        assert row["after"] is None
        assert row["after_mechanism"] == "none_metadata"
        assert row["rerun_at"]
        assert row["id"] in page
    assert "pass vacuously" in outcomes["clause_caveat"]
    assert "pass vacuously" in page


def test_unavailable_apply_log_has_no_live_provenance_path() -> None:
    census = json.loads(EVIDENCE.with_suffix(".json").read_text())
    assert census["apply_log"] is None
    assert census["apply_log_status"] == "unavailable"
    assert census["verification_20261205"]["historical_apply_log_available"] is False
    page = EVIDENCE.with_suffix(".html").read_text()
    assert "<tr><td>apply log</td><td><strong>Unavailable.</strong>" in page
    assert "dd-path-domain-rerun-apply.log" not in page
