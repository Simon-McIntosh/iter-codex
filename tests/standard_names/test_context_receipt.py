"""Tests for the per-stage context receipt and its census.

The receipt is the guard the section rests on, so these tests make both halves
of the control happen. A name carrying every channel must report complete at
every stage (the positive control). Withholding one channel from one stage must
make that stage's receipt name the omission and refuse to report complete, and
the census must count it (the negative control). A stage that expects a channel
and does not receive it is the failure this record exists to make visible, so
the verifying test is the negative one: a receipt that reports complete with a
channel withheld would pass every other test here.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from iter_codex.standard_names import context_receipt as cr

_TESTS = Path(__file__).resolve().parent


def _built_case_file(**kwargs):
    """Build the same complete case file the case-file tests build."""
    sys.path.insert(0, str(_TESTS))
    from test_case_file import _build

    return _build(**kwargs)


def test_a_name_with_every_channel_reports_complete_at_every_stage():
    """Positive control: the full record satisfies every stage's expectation."""
    record = _built_case_file()

    for stage in cr.STAGES:
        receipt = cr.receipt_for_stage(stage, record)
        assert receipt.complete is True, (stage, receipt.missing)
        assert receipt.missing == [], stage
        assert receipt.expected, stage
        assert all(receipt.channels[channel].present for channel in receipt.expected)


def test_a_withheld_channel_is_named_and_the_context_is_not_complete():
    """Negative control: the stage reports the omission, by name."""
    record = _built_case_file()

    receipt = cr.receipt_for_stage(
        "documentation", record, withhold=["enclosing_structure_text"]
    )

    assert receipt.complete is False
    assert receipt.missing == ["enclosing_structure_text"]
    assert receipt.withheld == ["enclosing_structure_text"]
    absent = receipt.channels["enclosing_structure_text"]
    assert absent.present is False
    assert "withheld" in absent.reason
    # The other channels still arrived, so the omission is specific.
    assert receipt.channels["grammar"].present is True


def test_the_census_counts_the_withheld_channel_and_ranks_it():
    """The negative control reaches the census as a counted omission."""
    record = _built_case_file()

    complete = [cr.receipt_for_stage(stage, record) for stage in cr.STAGES]
    withheld = [
        cr.receipt_for_stage(
            "documentation", record, withhold=["enclosing_structure_text"]
        )
    ]

    clean = cr.summarise(complete)
    assert clean["omissions"] == []
    assert clean["table"]["documentation"]["enclosing_structure_text"]["absent"] == 0

    counted = cr.summarise(complete + withheld)
    assert counted["table"]["documentation"]["enclosing_structure_text"]["absent"] == 1
    assert counted["table"]["documentation"]["enclosing_structure_text"]["present"] == 1
    top = counted["omissions"][0]
    assert (top["stage"], top["channel"], top["names"]) == (
        "documentation",
        "enclosing_structure_text",
        1,
    )


def test_an_absent_channel_absent_in_the_record_is_reported_not_ignored():
    """A channel that never arrived reads absent without any withholding."""
    content = {"target": {"id": "no_sources"}, "producer": {"status": "none"}}

    receipt = cr.receipt_from_content("extraction", "no_sources", content)

    assert receipt.complete is False
    assert "source_text" in receipt.missing
    assert "enclosing_structure_text" in receipt.missing
    assert "unit" in receipt.missing
    assert "coordinates" not in receipt.missing
    assert "coordinates" in cr.CHANNELS
    assert all("coordinates" not in expected for expected in cr.STAGE_CHANNELS.values())


def test_a_stage_rendering_never_reaches_a_model():
    """Rendering a stage's prompt is a template read; a model call would fail."""
    import iter_codex.discovery.base.llm as llm

    def _forbidden(*args, **kwargs):
        raise AssertionError("a receipt must never call a model")

    if hasattr(llm, "acall_llm_structured"):
        original_async = llm.acall_llm_structured
        llm.acall_llm_structured = _forbidden
    else:  # pragma: no cover - the call layer always defines it
        original_async = None
    original_sync = getattr(llm, "call_llm_structured", None)
    if original_sync is not None:
        llm.call_llm_structured = _forbidden
    try:
        record = _built_case_file()
        for stage in cr.STAGES:
            receipt = cr.receipt_for_stage(stage, record)
            assert receipt.prompt_chars > 0
    finally:
        if original_async is not None:
            llm.acall_llm_structured = original_async
        if original_sync is not None:
            llm.call_llm_structured = original_sync


def test_the_prompt_digest_is_stable_and_moves_with_the_text():
    record = _built_case_file()

    first = cr.receipt_for_stage("name_review", record)
    again = cr.receipt_for_stage("name_review", record)
    assert first.prompt_digest == again.prompt_digest

    other = cr.receipt_for_stage("documentation", record)
    assert other.prompt_digest != first.prompt_digest


def test_an_unknown_stage_or_withheld_channel_is_refused():
    record = _built_case_file()

    with pytest.raises(ValueError, match="unknown stage"):
        cr.receipt_from_content("telepathy", "x", {})

    with pytest.raises(ValueError, match="unknown withheld channel"):
        cr.receipt_from_case_file("extraction", record, withhold=["everything"])


def test_the_sink_holds_one_json_line_per_receipt(tmp_path):
    sink = tmp_path / "receipts.jsonl"
    record = _built_case_file()

    receipt = cr.receipt_for_stage("refinement", record)
    cr.record_receipt(receipt, sink=sink)

    lines = sink.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    import json

    payload = json.loads(lines[0])
    assert payload["stage"] == "refinement"
    assert payload["schema_id"] == cr.RECEIPT_SCHEMA
    assert payload["complete"] is True


def test_a_parent_stage_expects_the_children_channel():
    """A derived parent's children are a channel, not an empty source."""
    parent_content = {
        "target": {"id": "elongation_of_boundary"},
        "producer": {"status": "derived", "dd_paths": [], "derived": ["x"]},
        "children": {
            "status": "members",
            "statement": "2 child name(s)",
            "members": [
                {"name": "inner_elongation", "description": "a"},
                {"name": "outer_elongation", "description": "b"},
            ],
        },
        "incumbent": {"id": "elongation_of_boundary", "name": "x"},
        "grammar": {"status": "parsed", "segments": {}},
    }

    receipt = cr.receipt_from_content(
        "parent_enrichment", "elongation_of_boundary", parent_content
    )
    assert "children" in receipt.expected
    assert receipt.channels["children"].present is True
    assert "2 child name(s)" in receipt.channels["children"].reason

    non_parent = dict(
        parent_content,
        children={"status": "none", "statement": "no children", "members": []},
    )
    receipt = cr.receipt_from_content("parent_enrichment", "x", non_parent)
    assert receipt.channels["children"].present is True


def test_a_live_stage_context_records_what_the_stage_sent(tmp_path):
    """The production entry point records a receipt from a stage's own context."""
    from iter_codex.standard_names.context import build_compose_context

    context = dict(build_compose_context())
    context.update(
        {
            "item": {
                "id": "elongation_of_flux_surface",
                "name": "elongation_of_flux_surface",
                "kind": "scalar",
                "unit": "1",
                "description": "Elongation of a flux surface.",
                "dd_description": "Elongation of the flux surface.",
                "source_paths": ["dd:equilibrium/time_slice/profiles_1d/elongation"],
                "derived_children": ["inner_elongation"],
            },
            "anc": [{"path": "equilibrium", "text": "Equilibrium IDS."}],
            "sib": ["elongation_of_boundary"],
            "vector_neighbours": [{"id": "squareness_of_flux_surface"}],
            "coordinates": ["1"],
        }
    )
    sink = tmp_path / "stage.jsonl"

    receipt = cr.record_stage_receipt(
        "name_review",
        "elongation_of_flux_surface",
        context,
        prompt_text="the exact prompt",
        sink=sink,
    )

    assert receipt.complete is True, receipt.missing
    assert receipt.prompt_digest == cr.prompt_digest("the exact prompt")
    assert sink.exists()
    assert '"stage": "name_review"' in sink.read_text(encoding="utf-8")


def test_a_live_context_without_source_text_reports_the_omission():
    """A stage that sent no source text is not recorded as complete."""
    context = {
        "item": {"id": "no_text", "name": "no_text"},
        "vector_neighbours": [{"id": "x"}],
    }

    receipt = cr.record_stage_receipt("name_composition", "no_text", context)

    assert receipt.complete is False
    assert "source_text" in receipt.missing


def test_record_receipt_writes_to_the_default_sink_when_none_is_given(
    tmp_path, monkeypatch
):
    """A stage's receipt reaches a sink nobody configured.

    The default sink is what makes a live stage's record exist without the
    pipeline being wired to produce one; a receipt written only when an
    explicit sink or an environment override is supplied is one no stage
    writes in the course of its run. The home is temporary so the production
    path is exercised without touching the operator's real log.
    """
    monkeypatch.delenv(cr.RECEIPT_SINK_ENV, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    default = cr.DEFAULT_RECEIPT_SINK.expanduser()
    assert default.is_relative_to(tmp_path)

    written = cr.record_receipt(
        cr.receipt_from_content(
            "name_review", "elongation_of_flux_surface", {"target": {"id": "x"}}
        )
    )

    assert written == default
    assert default.exists()
    assert len(default.read_text(encoding="utf-8").splitlines()) == 1


def test_a_stage_receipt_never_reaches_the_default_sink_under_the_suite(
    tmp_path, monkeypatch
):
    """The suite redirects a stage's receipt away from the default sink.

    With a temporary home, a write through the production entry point must land
    in the suite's redirected sink rather than the default path under home. If
    the redirection is removed the write resolves under this temporary home and
    this assertion fails, which is what the guard exists to catch: no test in
    this directory may append a receipt to the operator's real log.
    """
    monkeypatch.setenv("HOME", str(tmp_path))
    default = cr.DEFAULT_RECEIPT_SINK.expanduser()
    assert default.is_relative_to(tmp_path)

    written = cr.record_receipt(
        cr.receipt_from_content(
            "name_composition", "redirect_probe", {"target": {"id": "redirect_probe"}}
        )
    )

    assert written != default
    assert written.is_relative_to(tmp_path)
    assert not default.exists()


def _case_file(name, path, text, unit="eV"):
    return {
        "target": {"id": name, "kind": "quantity"},
        "content": {
            "target": {"id": name, "kind": "quantity"},
            "incumbent": {
                "id": name,
                "name": name,
                "description": f"the {name}",
                "unit": unit,
                "kind": "quantity",
            },
            "sources": [
                {
                    "id": path,
                    "text": text,
                    "unit": unit,
                    "coordinates": ["rho_tor_norm"],
                    "enclosing": {
                        "status": "ok",
                        "statement": "1 enclosing statement(s)",
                        "statements": [
                            {
                                "path": path.rsplit("/", 1)[0],
                                "text": f"the enclosing {name} structure",
                            }
                        ],
                    },
                }
            ],
            "family": {"status": "none", "members": []},
            "neighbours": {"by_subject": {"members": []}, "by_locus": []},
            "children": {"status": "none", "members": []},
            "grammar": {"status": "unparsed", "segments": {}},
        },
    }


def test_two_names_render_two_distinct_prompts_at_the_composition_stages():
    """The per-name material reaches the keys the templates iterate.

    A prompt whose composition-stage context carries no per-name item renders
    the same text for every name, so a digest column built from it proves
    nothing. The two stages that iterate ``items`` must differ between names.
    """
    first = _case_file(
        "electron_temperature",
        "core_profiles/profiles_1d/electrons/temperature",
        "the temperature of the electron species",
    )
    second = _case_file(
        "ion_density",
        "core_profiles/profiles_1d/ion/density",
        "the density of the ion species",
        unit="m^-3",
    )
    for stage in ("name_composition", "name_review"):
        assert (
            cr.receipt_for_stage(stage, first).prompt_digest
            != cr.receipt_for_stage(stage, second).prompt_digest
        ), stage


def test_a_description_only_item_reports_source_text_absent():
    """A description is not source text.

    The channel answers whether the prompt carried the bound source text; an
    item that carries only an enriched description did not carry a source, so
    reporting the channel present would overstate the context.
    """
    content = cr.content_from_prompt_context(
        {"item": {"id": "desc_only", "description": "a described but unsourced name"}}
    )
    receipt = cr.receipt_from_content("name_review", "desc_only", content)

    assert receipt.channels["source_text"].present is False
    assert "source_text" in receipt.missing


def _planted_derived_parent(*, enclosing_status: str = "ok") -> dict:
    """A derived parent record whose children hold the source and enclosing text.

    The parent binds no DD source of its own, so the text that grounds it is
    the children's — the case-file shape a live build produces for a name
    whose only producer is a provenance node.
    """
    return {
        "target": {"kind": "name", "id": "planted_derived_parent"},
        "incumbent": {
            "id": "planted_derived_parent",
            "name": "planted_derived_parent",
            "kind": "scalar",
            "unit": "1",
        },
        "sources": [],
        "producer": {"status": "derived", "dd_paths": [], "derived": ["derived:x"]},
        "children": {
            "status": "members",
            "statement": "1 child name(s)",
            "members": [
                {
                    "name": "planted_child",
                    "unit": "1",
                    "description": "A child quantity.",
                    "kind": "scalar",
                    "sources": [
                        {
                            "id": "dd:section/leaf",
                            "exists": True,
                            "text": "The source statement of the child.",
                            "unit": "1",
                            "ndim": 0,
                            "data_type": "FLT_0D",
                            "coordinates": [],
                            "via": "planted_child",
                            "enclosing": {
                                "status": enclosing_status,
                                "statement": "1 enclosing statement",
                                "statements": [
                                    {"path": "section", "text": "Section statement."}
                                ],
                                "chain": [{"path": "section", "depth": 1}],
                                "chain_to_root": True,
                                "root": "section",
                                "is_root": False,
                            },
                        }
                    ],
                }
            ],
        },
        "family": {"status": "none", "statement": "no sibling family"},
        "neighbours": {
            "by_subject": {"status": "none", "statement": "no neighbour"},
            "by_locus": {"status": "none", "statement": "no neighbour"},
        },
        "grammar": {
            "status": "unparsed",
            "segments": {},
            "vocabulary": {"status": "none", "statement": "none", "entries": []},
            "registry": {"status": "none", "statement": "none", "entries": []},
            "conventions": {"status": "none", "statement": "none", "entries": []},
        },
    }


def test_a_derived_parent_receives_its_childrens_source_and_enclosing_text():
    """A name with no source of its own is judged on the text its children hold."""
    content = _planted_derived_parent()

    receipt = cr.receipt_from_content(
        "name_composition", "planted_derived_parent", content
    )

    assert receipt.complete is True, receipt.missing
    assert receipt.channels["source_text"].present is True
    assert "child source" in receipt.channels["source_text"].reason
    assert receipt.channels["enclosing_structure_text"].present


def test_a_planted_derived_parent_still_reports_a_withheld_enclosing_channel():
    """The children hold the text, and withholding the channel still refuses it."""
    content = _planted_derived_parent()

    receipt = cr.receipt_from_content(
        "name_composition",
        "planted_derived_parent",
        content,
        withhold=["enclosing_structure_text"],
    )

    assert receipt.missing == ["enclosing_structure_text"]
    assert receipt.channels["source_text"].present is True
    assert "withheld" in receipt.channels["enclosing_structure_text"].reason


def test_a_derived_parent_whose_children_bind_no_source_reports_the_reason():
    """A name with text nowhere is reported missing, with the reason stated."""
    content = _planted_derived_parent()
    content["children"]["members"][0]["sources"] = []

    receipt = cr.receipt_from_content("extraction", "planted_derived_parent", content)

    assert "source_text" in receipt.missing
    assert "none of its 1 child name(s) binds one" in (
        receipt.channels["source_text"].reason
    )


def _derived_context_with_child_text() -> dict:
    """A stage context whose derived parent binds nothing and whose child holds the text."""
    return {
        "item": {
            "id": "elongation_of_flux_surface",
            "name": "elongation_of_flux_surface",
            "kind": "scalar",
            "derived_children": [
                {
                    "name": "inner_elongation",
                    "description": "Elongation of the innermost flux surface.",
                    "unit": "1",
                    "sources": [
                        {
                            "id": "dd:equilibrium/time_slice/profiles_1d/elongation",
                            "exists": True,
                            "text": "Elongation of the flux surface.",
                            "unit": "1",
                            "coordinates": [],
                            "enclosing": {
                                "status": "ok",
                                "statement": "1 enclosing statement(s)",
                                "statements": [
                                    {"path": "equilibrium", "text": "Equilibrium IDS."}
                                ],
                            },
                            "via": "inner_elongation",
                        }
                    ],
                }
            ],
        },
        "anc": [{"path": "equilibrium", "text": "Equilibrium IDS."}],
    }


def test_a_live_context_child_text_reaches_a_derived_parents_receipt():
    """A parent that binds no source is read from its child's text, not from a stub.

    The production context gave every named target a source entry whether or
    not the item bound one, so a derived parent looked like a name whose single
    source carried no text and the child fallback was never consulted. The
    parent must contribute no source of its own, and the receipt must record
    both channels from the child.
    """
    context = _derived_context_with_child_text()

    content = cr.content_from_prompt_context(
        context, name="elongation_of_flux_surface"
    )
    receipt = cr.receipt_from_content(
        "documentation", "elongation_of_flux_surface", content
    )

    assert content["sources"] == []
    assert receipt.channels["source_text"].present is True
    assert receipt.channels["enclosing_structure_text"].present is True
    assert "child source" in receipt.channels["source_text"].reason


def test_a_live_context_keeps_the_sources_that_ground_each_child():
    """The children travel as rows carrying their sources, not as bare names.

    A child reduced to its name reaches the stage's prompt as an empty row and
    leaves the receipt with nothing to read, which is how the child text was
    lost on the live path even once the parent stopped fabricating a source.
    """
    context = _derived_context_with_child_text()

    content = cr.content_from_prompt_context(
        context, name="elongation_of_flux_surface"
    )

    members = content["children"]["members"]
    assert [member["name"] for member in members] == ["inner_elongation"]
    assert members[0]["sources"][0]["text"] == "Elongation of the flux surface."
    assert members[0]["sources"][0]["enclosing"]["status"] == "ok"
