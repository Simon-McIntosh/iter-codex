"""Every adopted naming rule reads a name and gives it one of three results.

The reader is calibrated against the 33 held-out incumbents whose verdicts
under the codified rules are already recorded: it must flag every real defect
any spelling detector can reach and none of the 13 names read as not defects,
and the spellings the lead has since ruled conforming stay unflagged. Each rule's
detector is exercised on a name that breaks it and on one that does not, and
the checks are shown to be load-bearing, so disabling the idiom or the detector
that carries a verdict changes that verdict. The cases the lead ruled on take
the ruled verdict.
"""

from __future__ import annotations

import ast
import copy
import json
import os
import runpy
import struct
from pathlib import Path

import pytest

from iter_codex.standard_names import audits

REPO_ROOT = Path(__file__).resolve().parents[2]
FRAGMENT = REPO_ROOT / "docs/evidence/fragments/sn-case-file-generation"
FAILURES = FRAGMENT / "incumbent-failures-under-codified-rules.json"
PACKET = FRAGMENT / "benchmark-second-round-packet.jsonl"
READER_SCRIPT = Path(
    os.environ.get(
        "NAME_READING_SCRIPT",
        str(
            REPO_ROOT
            / "docs/evidence/fragments/names-follow-the-rules/name-reading-round-two.py"
        ),
    )
)
READER_REPORT = (
    REPO_ROOT
    / "docs/evidence/fragments/names-follow-the-rules/name-reading-round-two.json"
)
FIGURE_SCRIPT = Path(
    os.environ.get(
        "NAME_READING_FIGURE_SCRIPT",
        str(
            REPO_ROOT
            / "docs/figures/names-follow-the-rules/name-reading-round-two/plot.py"
        ),
    )
)

RESULT_CONFORMS = audits.RESULT_CONFORMS
RESULT_BREAKS = audits.RESULT_BREAKS
RESULT_EDGE = audits.RESULT_EDGE


def _packet() -> dict[str, dict]:
    rows = (
        json.loads(line) for line in PACKET.read_text(encoding="utf-8").splitlines()
    )
    return {row["name"]: row for row in rows}


def _read(name: str, *, existing=(), **overrides):
    row = _packet().get(name, {})
    fields = {
        "description": row.get("definition", ""),
        "documentation": row.get("documentation", ""),
        "unit": row.get("unit"),
        "source_descriptions": row.get("source_descriptions") or (),
        "existing_names": tuple(existing),
    }
    fields.update(overrides)
    return audits.read_name_against_rules(name, **fields)


def test_seven_rules_are_read() -> None:
    assert audits.NAMING_RULES == tuple(f"NR-{n}" for n in range(1, 8))


def test_a_conforming_name_conforms() -> None:
    read = audits.read_name_against_rules(
        "electron_temperature",
        description="Temperature of the free electrons.",
        unit="eV",
    )
    assert read.result == RESULT_CONFORMS
    assert read.findings == ()


def test_identity_rule_fires_on_a_bare_species_density() -> None:
    read = audits.read_name_against_rules(
        "argon_density",
        description="Number density of argon ions across all charge states, excluding neutral argon.",
        unit="m^-3",
    )
    assert read.result == RESULT_BREAKS
    assert "NR-1" in read.breaking_rules


def test_identity_rule_fires_on_an_equivalent_electron_count() -> None:
    read = audits.read_name_against_rules(
        "accumulated_prefill_gas_count",
        description="Accumulated prefill gas count, expressed as an equivalent-electron count.",
        unit="1",
    )
    assert "NR-1" in read.breaking_rules


def test_specification_rule_stays_silent_when_a_sibling_separates_the_locus() -> None:
    read = audits.read_name_against_rules(
        "electron_density_at_outboard_midplane",
        description="Electron density at the outboard midplane.",
        existing_names=(
            "electron_density_at_outboard_midplane",
            "electron_density_at_inboard_midplane",
        ),
    )
    assert read.result == RESULT_CONFORMS


@pytest.mark.parametrize(
    "siblings",
    [(), ("ion_temperature_at_magnetic_axis", "ion_temperature_at_plasma_boundary")],
)
def test_a_definition_at_another_locus_breaks_the_named_quantity(siblings):
    controls = json.loads(
        (
            REPO_ROOT
            / "docs/evidence/fragments/names-follow-the-rules/planted-negative-controls.json"
        ).read_text()
    )
    control = next(
        row for row in controls if row["name"] == "ion_temperature_at_plasma_boundary"
    )
    read = audits.read_name_against_rules(
        control["name"],
        description=control["description"],
        documentation=control["documentation"],
        unit=control["unit"],
        existing_names=siblings,
    )
    assert read.result == RESULT_BREAKS
    assert "NR-2" in read.breaking_rules


def test_a_definition_that_omits_the_locus_leaves_a_documentation_edge():
    read = audits.read_name_against_rules(
        "ion_temperature_at_plasma_boundary", description="Ion temperature.", unit="eV"
    )
    assert read.result == RESULT_EDGE
    assert "NR-2" in read.edge_rules
    assert not read.breaking_rules


def test_a_breeding_ratio_counts_atoms_without_a_plasma_charge_class():
    read = audits.read_name_against_rules(
        "tritium_breeding_ratio_in_breeder_blanket_layer",
        description="Ratio of tritium atoms produced to fusion neutrons consumed in the breeder blanket layer.",
        unit="1",
    )
    assert read.result == RESULT_CONFORMS
    assert not read.breaking_rules


@pytest.mark.parametrize("charge_class", ["ion", "neutral", "atom"])
def test_a_species_pair_that_states_its_class_is_not_missing_it(charge_class):
    read = audits.read_name_against_rules(
        f"deuterium_tritium_{charge_class}_density",
        description=f"Number density of deuterium and tritium {charge_class} particles.",
        unit="m^-3",
    )
    assert read.result == RESULT_CONFORMS
    assert not read.breaking_rules


@pytest.mark.parametrize(
    "name",
    [
        row["member"]
        for row in json.loads(FAILURES.read_text())["later_rulings"]["moved"]
    ],
)
def test_a_settled_spelling_is_neither_a_detector_break_nor_a_calibration_defect(name):
    members = json.loads(FAILURES.read_text())
    assert len(members["later_rulings"]["moved"]) == 4
    assert name not in {row["member"] for row in members["real_defects"]}
    assert _read(name, existing=_packet()).result != RESULT_BREAKS
    report = json.loads(
        (
            REPO_ROOT
            / "docs/evidence/fragments/names-follow-the-rules/flag-causes-diagnosed.json"
        ).read_text()
    )
    for reader in ("chat", "whole"):
        scored = report["calibration"]["after"][reader]
        assert scored["real_total"] == len(members["real_defects"])
        assert scored["not_total"] == (
            len(members["not_defects_under_the_rules"])
            + len(members["later_rulings"]["moved"])
        )


def test_calibration_counts_current_labels_instead_of_superseded_floor_labels(
    tmp_path, monkeypatch
):
    script = (
        REPO_ROOT
        / "docs/evidence/fragments/names-follow-the-rules/flag-cause-diagnostic.py"
    )
    harness = runpy.run_path(str(script))
    members = json.loads(FAILURES.read_text())
    settled = [row["member"] for row in members["later_rulings"]["moved"]]
    prior = {
        "records": [
            {
                "name": name,
                "expected": "breaks_a_rule",
                "chat_result": RESULT_BREAKS,
                "whole_result": RESULT_BREAKS,
            }
            for name in [*settled, "defective_density"]
        ]
    }
    current = {
        "real_defects": [{"member": "defective_density"}],
        "later_rulings": {"moved": [{"member": name} for name in settled]},
    }
    owner = harness["calibration_base"]
    monkeypatch.setitem(
        owner.__globals__,
        "read_json",
        lambda path: current if path == harness["MEMBERS"] else prior,
    )
    path = tmp_path / "calibration.json"
    owner(path)
    scored = json.loads(path.read_text())
    for reader in ("chat", "whole"):
        assert scored[reader]["real_total"] == 1
        assert scored[reader]["not_total"] == 4


def test_refreshing_detector_controls_preserves_model_and_figure_observations(tmp_path):
    root = REPO_ROOT / "docs/evidence/fragments/names-follow-the-rules"
    before = json.loads((root / "flag-causes-diagnosed.json").read_text())
    path = tmp_path / "report.json"
    path.write_text(json.dumps(before))
    harness = runpy.run_path(str(root / "flag-cause-diagnostic.py"))
    harness["refresh_string_controls"](path, root / "planted-negative-controls.json")
    after = json.loads(path.read_text())
    for key in before.keys() - {"negative_controls"}:
        assert after[key] == before[key]
    for prior, current in zip(
        before["negative_controls"]["records"],
        after["negative_controls"]["records"],
        strict=True,
    ):
        assert {k: v for k, v in current.items() if k != "string_result"} == {
            k: v for k, v in prior.items() if k != "string_result"
        }
        if current["name"] == "ion_temperature_at_plasma_boundary":
            assert current["string_result"] == RESULT_BREAKS
            assert "string" in after["negative_controls"]["caught_by"][current["name"]]
    assert after["negative_controls"]["all_caught"]


def test_owner_rule_accepts_a_gas_flow_that_states_its_owner() -> None:
    read = audits.read_name_against_rules(
        "gas_flow_of_valve",
        description="Gas throughput delivered through a gas-injection valve.",
        unit="Pa.m^3.s^-1",
    )
    assert read.result == RESULT_CONFORMS
    assert read.edge_rules == ()


def test_owner_rule_breaks_an_unnamed_owner_gas_flow() -> None:
    read = audits.read_name_against_rules(
        "gas_flow",
        description="Gas throughput.",
        unit="Pa.m^3.s^-1",
    )
    assert "NR-3" in read.breaking_rules


def test_parent_rule_fires_when_no_child_carries_the_parent_words() -> None:
    read = audits.read_name_against_rules(
        "coefficient",
        description="A dimensionless coefficient.",
        children=("upper_triangularity", "lower_triangularity"),
    )
    assert "NR-4" in read.breaking_rules


def test_settled_term_rule_fires_on_a_curvature_radius_named_as_a_radius() -> None:
    read = audits.read_name_against_rules(
        "radius_of_poloidal_field_coil",
        description="Radius of curvature of one contour arc of the coil.",
        unit="m",
    )
    assert "NR-5" in read.breaking_rules


def test_transfer_rule_fires_when_the_donor_population_is_missing() -> None:
    read = audits.read_name_against_rules(
        "co_passing_fast_ion_charge_state_power_density_due_to_collisions",
        description=(
            "Rate of collisional energy transfer per unit volume from co-passing "
            "fast particles to fast ions of one specified charge state."
        ),
        unit="W.m^-3",
    )
    assert "NR-6" in read.breaking_rules


def test_one_name_rule_fires_on_an_accounting_word_duplicate() -> None:
    read = audits.read_name_against_rules(
        "accumulated_total_gas_count",
        description="Cumulative gas count.",
        unit="1",
        existing_names=(
            "accumulated_total_gas_count",
            "accumulated_total_gas_equivalent_electron_count",
        ),
    )
    assert "NR-7" in read.breaking_rules


def test_each_read_records_the_rules_version() -> None:
    from iter_codex.llm.prompt_loader import composition_rules_version

    read = audits.read_name_against_rules("electron_temperature", description="x")
    assert read.rules_version == composition_rules_version()
    assert (
        audits.build_rules_read(
            [{"sn_id": "electron_temperature", "description": "x"}],
            rules_version="9.9",
        ).rules_version
        == "9.9"
    )


@pytest.mark.parametrize(
    ("rule_id", "examples"),
    (
        ("NR-7", ("radius_of_calibration_optic",)),
        (
            "NR-5",
            (
                "parallel_pressure_bessel_2",
                "perturbed_gyrocenter_parallel_pressure_bessel_2",
                "neutral_particle_flux_of_calibration_vessel_due_to_pumping",
                "particle_source_rate_of_calibration_plasma_due_to_escape",
            ),
        ),
        ("NR-1", ("thermal_electron_power_of_calibration_plasma",)),
    ),
)
def test_reader_rules_text_carries_each_ruling(
    rule_id: str, examples: tuple[str, ...]
) -> None:
    from iter_codex.standard_names.name_reading import reading_rules_text

    text = reading_rules_text()
    assert f"## {rule_id} " in text
    for example in examples:
        assert f"`{example}`" in text


def test_round_two_uses_the_shared_measurement_scoring_helpers() -> None:
    tree = ast.parse(READER_SCRIPT.read_text(encoding="utf-8"))
    functions = {
        node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)
    }
    duplicated_helpers = {
        "strata",
        "sampled_indices",
        "curve",
        "probability_array",
        "area_summary",
        "wilson",
        "rate_pair",
        "threshold",
        "paired_gain",
    }

    assert not duplicated_helpers.intersection(functions)
    score_calls = [
        node.func for node in ast.walk(functions["score"]) if isinstance(node, ast.Call)
    ]
    assert any(
        isinstance(call, ast.Subscript)
        and isinstance(call.value, ast.Name)
        and call.value.id == "SHARED_SCORING"
        and isinstance(call.slice, ast.Constant)
        and call.slice.value == "score"
        for call in score_calls
    )

    aliases = [
        node
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "paired_gain"
            for target in node.targets
        )
    ]
    assert len(aliases) == 1
    value = aliases[0].value
    assert isinstance(value, ast.Subscript)
    assert isinstance(value.value, ast.Name)
    assert value.value.id == "SHARED_SCORING"
    assert isinstance(value.slice, ast.Constant)
    assert value.slice.value == "paired_gain"


def test_report_check_rejects_stale_rules_in_the_submitted_question(
    monkeypatch,
) -> None:
    import runpy

    report = json.loads(READER_REPORT.read_text(encoding="utf-8"))
    assert report["rules_version"] == "3.4"
    assert report["rules_text"].startswith("Rules version: 3.4\n")
    instructions = report["question"]["breaks"]["instructions"]
    stale_version = report["arms"]["perplexity/pplx-decider-v1.3:free"][
        "baseline_rules_version"
    ]
    assert stale_version == "3.3"
    tools = runpy.run_path(str(READER_SCRIPT))
    # Historical reports are checked against the exact rules they submitted.
    context = tools["check"].__globals__
    monkeypatch.setitem(context, "rules_version", lambda: report["rules_version"])
    monkeypatch.setitem(context, "reading_rules_text", lambda: report["rules_text"])
    assert tools["check"](report) == []
    report["question"]["breaks"]["instructions"] = instructions.replace(
        f"Rules version: {report['rules_version']}\n",
        f"Rules version: {stale_version}\n",
        1,
    )

    assert "rules_version" in tools["check"](report)


def _round_four_tools():
    import runpy

    return runpy.run_path(
        str(
            REPO_ROOT
            / "docs/evidence/fragments/names-follow-the-rules/name-reading-round-four.py"
        )
    )


def _round_four_report():
    path = (
        REPO_ROOT
        / "docs/evidence/fragments/names-follow-the-rules/name-reading-round-four.json"
    )
    return json.loads(path.read_text(encoding="utf-8"))


def test_submitted_reading_report_passes_checks() -> None:
    assert _round_four_tools()["check"](_round_four_report()) == []


def test_report_carries_the_corrected_population_and_paired_probabilities() -> None:
    report = _round_four_report()
    population = report["scored_population"]
    assert population["name_count"] == 292
    assert len(population["names"]) == len(population["labels"]) == 292
    assert len(population["original_labels"]) == 292
    assert population["label_corrections"] == 11
    corrections = population["label_correction_details"]
    corrected_names = {
        name
        for name, original, corrected in zip(
            population["names"],
            population["original_labels"],
            population["labels"],
            strict=True,
        )
        if original != corrected
    }
    assert corrected_names == {row["name"] for row in corrections}
    assert len(corrected_names) == 11
    for arm in report["models"].values():
        scored = arm["corrected_292"]
        assert len(scored["probabilities"]) == 292
        assert len(scored["baseline_3_5_probabilities"]) == 292


def test_round_four_uses_the_shared_scoring_owner() -> None:
    tools = _round_four_tools()
    assert tools["SCORING"] is tools["SHARED"]["SHARED_SCORING"]
    source_path = (
        REPO_ROOT
        / "docs/evidence/fragments/names-follow-the-rules/name-reading-round-four.py"
    )
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    definitions = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
    assert not definitions.intersection(
        {"auc", "bootstrap_area", "paired_area_change", "rate", "operating_rates"}
    )
    metric_functions = {"build_report", "holdout_metrics"}
    shared_calls = {
        node.func.slice.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Subscript)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "SCORING"
        and isinstance(node.func.slice, ast.Constant)
        and any(
            isinstance(parent, ast.FunctionDef)
            and parent.name in metric_functions
            and node in ast.walk(parent)
            for parent in tree.body
            if isinstance(parent, ast.FunctionDef)
        )
    }
    assert {"score", "paired_gain", "auc_summary", "_rate_pair", "rates"} <= (
        shared_calls
    )


def test_report_check_refuses_an_unadjudicated_label_change() -> None:
    report = json.loads(json.dumps(_round_four_report()))
    population = report["scored_population"]
    corrected_names = {row["name"] for row in population["label_correction_details"]}
    index = next(
        index
        for index, name in enumerate(population["names"])
        if name not in corrected_names
    )
    population["labels"][index] = 1 - population["labels"][index]
    failures = _round_four_tools()["check"](report)
    assert "label_correction_population" in failures


def test_report_check_refuses_a_protected_holdout_quote() -> None:
    report = json.loads(json.dumps(_round_four_report()))
    packet_path = (
        REPO_ROOT
        / "docs/evidence/fragments/names-follow-the-rules/round-three/holdout-packet.json"
    )
    packet = json.loads(packet_path.read_text(encoding="utf-8"))
    name = packet[0]["name"]
    extra = f"\nConstructed quotation control: `{name}`."
    report["rules_text"] += extra
    report["question"]["breaks"]["instructions"] += extra
    failures = _round_four_tools()["check"](report)
    assert f"name_quotation:protected_holdout:{name}" in failures


def test_quotation_guard_refuses_a_scored_name_in_the_new_rules() -> None:
    checker = _round_four_tools()["name_quotation_failures"]
    name = "constructed_scored_test_fixture"
    failures = checker([f"`{name}`"], "", [name], [], set())
    assert failures == [f"name_quotation:scored:{name}"]


def test_quotation_guard_also_refuses_a_holdout_name() -> None:
    checker = _round_four_tools()["name_quotation_failures"]
    name = "constructed_holdout_test_fixture"
    failures = checker([f"`{name}`"], "", [], [name], set())
    assert failures == [f"name_quotation:first_holdout:{name}"]


def test_round_two_figure_tracks_report_intervals_and_keeps_its_labels(
    tmp_path: Path,
) -> None:
    import matplotlib.pyplot as plt

    report = json.loads(READER_REPORT.read_text(encoding="utf-8"))
    plot = runpy.run_path(str(FIGURE_SCRIPT))
    figure, axes = plot["build_figure"](report)
    labels = [plot["ARM_LABELS"][arm] for arm in report["arms_order"]]
    assert len(axes) == 2
    assert [axis.get_title() for axis in axes] == ["", ""]
    assert [axis.get_xlabel() for axis in axes] == [
        "Detection-curve area [AUC]",
        "Paired AUC gain [ΔAUC]",
    ]
    for axis in axes:
        assert [tick.get_text() for tick in axis.get_yticklabels()] == labels
    assert [tick.get_text() for tick in axes[0].get_xticklabels()] == [
        "0.85",
        "0.90",
        "0.95",
        "1.00",
    ]
    assert [tick.get_text() for tick in axes[1].get_xticklabels()] == [
        "−0.04",
        "−0.02",
        "0.00",
        "+0.02",
        "+0.04",
    ]
    for axis, key, field in (
        (axes[0], "area", "bootstrap_95"),
        (axes[1], "paired_gain_over_baseline", "paired_bootstrap_95"),
    ):
        lower, upper = axis.get_xlim()
        for arm in report["arms"].values():
            low, high = arm[key][field]
            assert lower <= low <= high <= upper
    plt.close(figure)

    changed = copy.deepcopy(report)
    changed["arms"][report["arms_order"][0]]["area"]["bootstrap_95"] = [0.78, 1.04]
    changed["arms"][report["arms_order"][0]]["paired_gain_over_baseline"][
        "paired_bootstrap_95"
    ] = [-0.07, 0.08]
    expanded_figure, expanded_axes = plot["build_figure"](changed)
    area_limits = expanded_axes[0].get_xlim()
    gain_limits = expanded_axes[1].get_xlim()
    assert area_limits[0] < 0.78 and area_limits[1] > 1.04
    assert gain_limits[0] < -0.07 and gain_limits[1] > 0.08
    plt.close(expanded_figure)

    svg_path = tmp_path / "area-and-gain.svg"
    png_path = tmp_path / "area-and-gain.png"
    plot["draw"](report, svg_path, png_path)
    svg = svg_path.read_text(encoding="utf-8")
    assert "<text" not in svg
    assert "<path" in svg
    png = png_path.read_bytes()
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    assert struct.unpack(">II", png[16:24]) == (2800, 1440)


def test_the_controls_are_met() -> None:
    """Every real defect but one flagged, none of the not-defects.

    One real defect breaks only against the definition: its name states an
    electron quantity and the definition quietly makes it the thermal energy
    confinement time, so no spelling detector can see it and the model readers
    carry it.
    """
    data = json.loads(FAILURES.read_text(encoding="utf-8"))
    packet = _packet()
    population = set(packet)
    real = [row["member"] for row in data["real_defects"]]
    not_defects = [row["member"] for row in data["not_defects_under_the_rules"]]
    settled = [
        row["member"]
        for row in data["later_rulings"]["moved"]
        if row["member"] in population
    ]

    caught = [
        name
        for name in real
        if _read(name, existing=population).result == RESULT_BREAKS
    ]
    flagged = [
        name
        for name in not_defects
        if _read(name, existing=population).result == RESULT_BREAKS
    ]
    still = [
        name
        for name in settled
        if _read(name, existing=population).result == RESULT_BREAKS
    ]

    assert len(caught) >= len(real) - 1, (
        f"only {len(caught)}/{len(real)} real defects flagged: {caught}"
    )
    assert len(flagged) == 0, (
        f"{len(flagged)}/{len(not_defects)} not-defects flagged: {flagged}"
    )
    assert still == [], f"ruled spellings still flagged: {still}"


def test_the_ruled_cases_take_the_ruled_verdict() -> None:
    """The lead's rulings decide the cases the rules left open."""
    ruled_break = {
        "minimum_gas_flow": (
            "NR-3",
            "Smallest pressure-volume gas throughput a gas injection valve "
            "can reliably deliver.",
        ),
        "maximum_gas_flow": (
            "NR-3",
            "Largest pressure-volume throughput a gas injection valve can "
            "reliably deliver.",
        ),
        "radial_coordinate_at_inboard_midplane": (
            "NR-3",
            "Major-radius coordinate of a magnetic flux surface at its inboard "
            "midplane intersection.",
        ),
        "radial_coordinate_at_outboard_midplane": (
            "NR-3",
            "Major-radius coordinate of a magnetic flux surface at the outboard "
            "midplane.",
        ),
        "beryllium_density": (
            "NR-1",
            "Number density of beryllium ions across all positive charge states.",
        ),
        "nitrogen_density_at_divertor_target": (
            "NR-1",
            "Number density of the nitrogen species at the divertor target.",
        ),
        "minor_length_of_antenna_strap": (
            "NR-5",
            "Length of the side inclined at angle beta in the oblique "
            "cross-section of an ICRH antenna strap.",
        ),
        "minor_length_of_conductor_cross_section": (
            "NR-5",
            "Length of the parallelogram side inclined at angle beta in the "
            "oblique cross-section of a conductor.",
        ),
        "minor_length_of_iron_core_segment": (
            "NR-5",
            "Length of the beta-side of the segment's oblique poloidal cross-section.",
        ),
        "minor_length_of_passive_loop_element": (
            "NR-5",
            "Length of the minor, beta-inclined side of a parallelogram-shaped "
            "cross-section in a passive conductor element.",
        ),
    }
    for name, (rule, description) in ruled_break.items():
        read = audits.read_name_against_rules(name, description=description, unit="1")
        assert read.result == RESULT_BREAKS, (
            f"{name} is ruled breaking under {rule}: {read.result}"
        )
        assert rule in read.breaking_rules, (name, read.findings)

    for name in (
        "gas_flow_due_to_pumping",
        "total_gas_flow_due_to_pumping",
        "gas_flow_of_valve",
    ):
        read = audits.read_name_against_rules(
            name,
            description="Gas throughput delivered through a gas-injection valve.",
            unit="Pa.m^3.s^-1",
        )
        assert read.result == RESULT_CONFORMS, (
            f"{name} states what the ruling requires and conforms: {read.result}"
        )


def test_a_species_pair_stays_open() -> None:
    for name in (
        "deuterium_tritium_density",
        "ratio_of_volume_averaged_deuterium_tritium_density_to_volume_averaged_electron_density",
    ):
        read = audits.read_name_against_rules(
            name,
            description="Number density of the deuterium-tritium mixture.",
            unit="m^-3",
        )
        assert read.result == RESULT_EDGE, (name, read.result, read.findings)
        assert "NR-1" in read.edge_rules
        assert not read.breaking_rules, (name, read.findings)


def test_a_fuel_mix_density_over_ions_states_its_class() -> None:
    """The 2026-12-02 fuel-mix ruling: a density over ions carries `ion`."""
    read = audits.read_name_against_rules(
        "deuterium_tritium_density",
        description=(
            "Number density of deuterium-tritium fuel ions treated as one "
            "effective species, including all ionic charge states."
        ),
        unit="m^-3",
    )
    assert read.result == RESULT_BREAKS, read.findings
    assert "NR-1" in read.breaking_rules


def test_run_audits_tags_a_naming_rule_finding(monkeypatch) -> None:
    candidate = {
        "id": "argon_density",
        "description": "Number density of argon ions, excluding neutral argon.",
        "documentation": "",
        "unit": "m^-3",
    }
    issues = audits.run_audits(candidate)
    assert any(issue.startswith("audit:NR-1:") for issue in issues), issues


def test_the_species_idiom_is_load_bearing(monkeypatch) -> None:
    """Disabling the element vocabulary alone drops the bare-species verdict."""
    name = "hydrogen_density_at_limiter"
    before = _read(name)
    assert before.result == RESULT_BREAKS
    monkeypatch.setattr(audits, "_SPECIES_TOKENS", ())
    assert _read(name).result == RESULT_CONFORMS


def test_the_transfer_detector_is_load_bearing(monkeypatch) -> None:
    name = "co_passing_fast_ion_charge_state_power_density_due_to_collisions"
    assert _read(name).result == RESULT_BREAKS
    monkeypatch.setattr(audits, "_read_transfer", lambda *args, **kwargs: [])
    assert _read(name).result == RESULT_CONFORMS


def test_an_edge_case_never_reports_a_broken_rule() -> None:
    """A case the rules do not settle is listed, never decided."""
    result = audits.build_rules_read(
        [
            {
                "sn_id": "deuterium_tritium_density",
                "description": "Number density of the deuterium-tritium mixture.",
                "unit": "m^-3",
                "name_stage": "accepted",
            }
        ]
    )
    (state,) = result.states
    assert state.result == RESULT_EDGE
    assert state.breaking_rules == ()
    assert result.counts_by_result()[RESULT_EDGE] == 1
    assert result.checks["NR-1"].edge_cases == ("deuterium_tritium_density",)


@pytest.mark.parametrize(
    ("name", "rule"),
    (
        ("hydrogen_density_at_limiter", "NR-1"),
        ("radius_of_poloidal_field_coil", "NR-5"),
        ("co_passing_fast_ion_charge_state_power_density_due_to_collisions", "NR-6"),
    ),
)
def test_each_finding_names_the_rule_and_quotes_its_evidence(name, rule) -> None:
    read = _read(name)
    finding = next(item for item in read.findings if item.rule == rule)
    assert finding.words
    assert finding.evidence
    assert (rule, finding.verdict, finding.evidence) in {
        (item.rule, item.verdict, item.evidence) for item in read.findings
    }
