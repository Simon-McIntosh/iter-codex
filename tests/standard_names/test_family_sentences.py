"""One stored sentence per species family, rendered into every member.

A species family is the set of names that differ only in the species they name.
Its members must carry the family's stored sentence with the species
substituted, so a family states one wording rather than one template per
member. These tests hold the stored sentences to the ruled form and hold a
member's stored definition to the rendering; a member written in other words is
refused before it is persisted.
"""

from __future__ import annotations

import re

import pytest
from imas_standard_names.grammar.terms import AppliedConventions

from iter_codex.standard_names.context import conventions_context_for
from iter_codex.standard_names.docs_gates import (
    SPECIES_FAMILY_SENTENCES,
    SPECIES_POPULATION_SENTENCE,
    HouseStyleFindingClass,
    SharedPartAltered,
    conformance_findings,
    description_with_population,
    house_style_findings,
    refuse_altered_shared_parts,
    registry_template_texts,
    shared_part_sentences,
    species_family,
    species_family_description,
    species_family_sentence,
)
from iter_codex.standard_names.worker_tasks import (
    worker_generate_docs as owning_worker,
)

#: The families whose members count a species number density. The ruled
#: population statement is the one every such family states.
DENSITY_FAMILIES = (
    "<X>_ion_density",
    "<X>_ion_density_at_divertor_target",
    "<X>_ion_density_at_internal_transport_barrier",
    "<X>_ion_density_at_limiter",
    "<X>_ion_density_at_magnetic_axis",
    "<X>_ion_density_at_pedestal_top",
    "<X>_density_at_plasma_boundary",
    "<X>_ion_density_at_plasma_boundary",
    "flux_surface_averaged_<X>_density_at_plasma_boundary",
    "line_averaged_<X>_ion_density",
    "volume_averaged_<X>_ion_density",
    "ratio_of_<X>_ion_density_to_electron_density",
    "ratio_of_volume_averaged_<X>_ion_density_to_volume_averaged_electron_density",
)

#: One member name per family: the family key with its species substituted.
FAMILY_MEMBERS = {key: key.replace("<X>", "argon") for key in SPECIES_FAMILY_SENTENCES}


def _written(name: str) -> str:
    """A model-written definition whose opening follows the selected template."""

    conventions = conventions_context_for(name)
    if conventions:
        applied = AppliedConventions.model_validate(conventions)
        selected = registry_template_texts(applied.templates, "")
        if selected.candidate_openings:
            opening = selected.candidate_openings[0][1]
            opening = opening.replace("{subject}", "argon ions").replace(
                "{operand}", "the argon ion number density"
            )
            if not opening.endswith((".", "!", "?")):
                opening = f"{opening}."
            return f"{opening}\n\nA note specific to this name alone."
    return "A note specific to this name alone."


def _render(name: str) -> str:
    return owning_worker._documentation_with_registry_form(
        name, _written(name), conventions_context_for(name)
    )


def _assert_family_follows_opening(rendered: str, sentence: str) -> None:
    """The family sentence comes before anything the name states for itself.

    A template opening that is a bare noun phrase is completed by joining it to
    the sentence after it, so the stored wording heads the opening paragraph.
    Every other template gives the family sentence its own paragraph directly
    after the opening. In both shapes nothing of the name's own precedes it.
    """

    paragraphs = rendered.split("\n\n")
    own_text = "A note specific to this name alone."
    assert rendered.count(sentence) == 1, rendered
    if paragraphs[0].startswith(own_text):
        # No template offers an opening for this family, so there is no
        # template sentence for the family wording to follow; it takes the
        # paragraph after the opening one.
        assert paragraphs[1].startswith(sentence), rendered
        return
    assert sentence in paragraphs[0] or paragraphs[1].startswith(sentence), rendered
    assert rendered.index(sentence) < rendered.index(own_text), rendered


def test_every_stored_family_sentence_varies_only_in_the_species() -> None:
    """Every family has a sentence whose only variable is the species."""

    assert len(SPECIES_FAMILY_SENTENCES) == 23
    for key, sentence in SPECIES_FAMILY_SENTENCES.items():
        assert sentence.count("<X>") == 1, key
        assert "COCOS" not in sentence, key


def test_the_density_families_state_the_ruled_population_statement() -> None:
    """The ruled statement appears as ruled in every density family's sentence."""

    assert len(DENSITY_FAMILIES) == 13
    for key in DENSITY_FAMILIES:
        assert SPECIES_POPULATION_SENTENCE in SPECIES_FAMILY_SENTENCES[key], key


def test_no_family_sentence_states_a_population_including_neutrals() -> None:
    """No stored sentence contradicts the ruled population."""

    for key, sentence in SPECIES_FAMILY_SENTENCES.items():
        lowered = sentence.lower()
        assert "including neutral" not in lowered, key
        assert "with neutral atoms included" not in lowered, key
        assert "including all particles" not in lowered, key


def test_a_member_written_away_from_its_family_sentence_is_refused() -> None:
    """A stored definition that is not the rendering is refused, family by family.

    The guarded thing is made to happen: every family's member is handed a
    definition that does not carry the family's sentence, and the writer's own
    refusal rejects it before anything is stored.
    """

    for name in FAMILY_MEMBERS.values():
        with pytest.raises(SharedPartAltered) as raised:
            refuse_altered_shared_parts(
                name,
                "The species population is described in this name's own words.",
                None,
            )
        assert "species_family:" in str(raised.value), name


def test_a_rendered_member_carries_its_family_sentence() -> None:
    """The writer installs the family sentence, with the species substituted."""

    families = (
        "<X>_ion_density",
        "line_averaged_<X>_ion_density",
        "toroidal_<X>_velocity_at_plasma_boundary",
    )
    for key in families:
        name = key.replace("<X>", "argon")
        sentence = species_family_sentence(name)
        assert sentence is not None
        rendered = _render(name)
        assert sentence in rendered, name


def test_the_members_of_a_family_carry_one_description() -> None:
    """Every member's description is the family's one wording, species apart.

    Each member is handed a written description of its own, differing in a way
    the species substitution cannot collapse, and the stored description is
    asserted directly. Deleting the family branch of
    ``description_with_population`` leaves three distinct templates and three
    written descriptions here, so this test goes red on that deletion.
    """

    for key in SPECIES_FAMILY_SENTENCES:
        members = [key.replace("<X>", token) for token in ("argon", "neon", "iron")]
        word_re = re.compile(
            "|".join(sorted(("argon", "neon", "iron"), key=len, reverse=True)),
            re.IGNORECASE,
        )
        templates = {
            re.sub(
                r"\s+",
                " ",
                word_re.sub(
                    "<X>",
                    description_with_population(
                        member,
                        f"Written in the model's own words, variant {members.index(member)}.",
                    ),
                ),
            )
            for member in members
        }
        assert len(templates) == 1, (key, templates)
        for member in members:
            assert description_with_population(
                member, "Any other wording the model offered."
            ) == species_family_description(member), key


def test_a_family_sentence_is_carried_beside_the_operator_wording() -> None:
    """The family sentence is the family's part; operators are rendered too."""

    name = "flux_surface_averaged_argon_density_at_plasma_boundary"
    anchors = {anchor for anchor, _ in shared_part_sentences(name, None)}
    assert anchors == {
        "species_family:flux_surface_averaged_<X>_density_at_plasma_boundary"
    }
    rendered = owning_worker._documentation_with_registry_form(
        name,
        "A note specific to this name alone.",
        conventions_context_for(name),
    )
    assert "Flux-surface-averaged number density of argon ions" in rendered
    assert SPECIES_POPULATION_SENTENCE in rendered


def test_a_family_sentence_is_the_paragraph_after_the_opening() -> None:
    """The family sentence follows the opening, never replacing it.

    The registry template owns a name's opening; the family sentence takes its
    own paragraph directly after it and before anything the name states for
    itself.
    """

    name = "<X>_ion_density".replace("<X>", "argon")
    sentence = species_family_sentence(name)
    assert sentence is not None
    rendered = _render(name)
    _assert_family_follows_opening(rendered, sentence)


@pytest.mark.timeout(300)
def test_every_family_member_renders_without_a_registry_finding() -> None:
    """Every family's rendering carries its sentence and raises no veto.

    The review seat refuses documentation for a template opening it cannot
    render, so each family member is rendered and held to zero barring
    findings. A family that states a modifier the subject template cannot
    match, or that loses its sentence from the position after the opening,
    fails here.
    """

    barring = {
        HouseStyleFindingClass.TEMPLATE_OPENING,
        HouseStyleFindingClass.FORBIDDEN_EQUATION_VARIANT,
        HouseStyleFindingClass.FORBIDDEN_LOCUS_GLOSS,
        HouseStyleFindingClass.LOCUS_DEFINITION,
        HouseStyleFindingClass.NON_CANONICAL_EQUATION,
    }
    for key in SPECIES_FAMILY_SENTENCES:
        name = key.replace("<X>", "argon")
        sentence = species_family_sentence(name)
        assert sentence is not None, key
        rendered = _render(name)
        _assert_family_follows_opening(rendered, sentence)
        conventions = AppliedConventions.model_validate(conventions_context_for(name))
        findings = [
            finding
            for finding in house_style_findings(conventions, documentation=rendered)
            if finding.finding_class in barring
        ]
        assert findings == [], (key, [f.detail for f in findings])


def test_a_family_sentence_written_elsewhere_is_placed_after_the_opening() -> None:
    """A family sentence in the wrong place is moved, not left where it landed."""

    from iter_codex.standard_names.docs_gates import replace_altered_shared_parts

    name = "<X>_ion_density".replace("<X>", "argon")
    sentence = species_family_sentence(name)
    assert sentence is not None
    documentation = (
        f"A note about argon ions.\n\nThe ion flow is collisional.\n\n{sentence}"
    )
    rendered = replace_altered_shared_parts(
        documentation, (("species_family:<X>_ion_density", sentence),)
    )
    paragraphs = rendered.split("\n\n")
    assert paragraphs[0] == "A note about argon ions.", rendered
    assert paragraphs[1] == sentence, rendered
    assert rendered.count(sentence) == 1, rendered


@pytest.mark.timeout(300)
def test_the_template_gate_refuses_a_family_sentence_as_the_opening() -> None:
    """A definition opened by its family sentence is reported, not accepted.

    The registry template owns the opening and the family sentence follows it.
    Every family's sentence placed at the opening is a TEMPLATE_OPENING
    finding, decided by the name: a template placeholder is a wildcard, so a
    family sentence that begins with the template's fixed wording matches the
    template pattern and only the name-aware check refuses it.
    """

    refused = []
    for key in SPECIES_FAMILY_SENTENCES:
        name = key.replace("<X>", "argon")
        sentence = species_family_sentence(name)
        assert sentence is not None, key
        documentation = f"{sentence}\n\nA note specific to this name alone."
        classes = {
            finding.finding_class
            for finding in conformance_findings(name, documentation=documentation)
        }
        if HouseStyleFindingClass.TEMPLATE_OPENING in classes:
            refused.append(key)
    assert refused == list(SPECIES_FAMILY_SENTENCES), [
        key for key in SPECIES_FAMILY_SENTENCES if key not in refused
    ]


@pytest.mark.timeout(300)
def test_the_template_gate_accepts_the_family_sentence_after_the_opening() -> None:
    """The writer's ruled order is not reported as a family-first opening."""

    for key in SPECIES_FAMILY_SENTENCES:
        name = key.replace("<X>", "argon")
        sentence = species_family_sentence(name)
        assert sentence is not None, key
        documentation = (
            "A note specific to this name alone.\n\n"
            f"{sentence}\n\nA further note specific to this name alone."
        )
        findings = conformance_findings(name, documentation=documentation)
        reported = [
            finding.detail
            for finding in findings
            if finding.registry_entry.startswith("family:")
        ]
        assert not reported, (key, reported)
