"""Every path that reports or acts on a duplicate reads the one measured configuration."""

from __future__ import annotations

import asyncio
import math

import pytest

from iter_codex.standard_names.duplicate_detection import (
    DETECTION,
    configuration_fingerprint,
    lexical_overlap,
    passes_candidate_gate,
    verdict,
)
from iter_codex.standard_names.near_duplicates import build_worklist
from iter_codex.standard_names.review.audits import (
    DuplicateComponent,
    run_duplicate_detection,
)
from iter_codex.standard_names.review.consolidation import resolve_duplicates


def _name(name: str, vector: list[float] | None = None) -> dict:
    return {
        "id": name,
        "name": name,
        "unit": "m^-3",
        "kind": "scalar",
        "physics_domain": "transport",
        "description": name.replace("_", " "),
        "embedding": vector or [1.0, 0.0],
        "description_embedding": vector or [1.0, 0.0],
    }


def test_the_published_configuration_is_the_delivered_one():
    """The values the measurement fixed are the values every path reads."""
    assert DETECTION.model == "perplexity/pplx-decider-v1.3:free"
    assert DETECTION.cosine_gate == 0.85
    assert DETECTION.lexical_gate == 0.6
    assert DETECTION.name_veto == 0.1
    assert DETECTION.record_threshold == 0.5


def test_a_component_defaults_to_the_delivered_fingerprint():
    component = DuplicateComponent(names=["a", "b"], max_similarity=0.99)
    assert component.configuration == configuration_fingerprint()


def test_settlement_refuses_a_component_from_another_configuration():
    foreign = DuplicateComponent(
        names=["a", "b"], max_similarity=0.99, configuration="0" * 64
    )
    with pytest.raises(ValueError, match="delivered detection configuration"):
        resolve_duplicates([foreign], [])


def test_review_candidate_gate_is_the_delivered_lexical_gate():
    """A pair just over the delivered lexical gate is a candidate; just under is not."""
    # Three shared tokens of four → Jaccard 0.75, over the 0.6 gate.
    over = ["alpha_beta_gamma_delta", "alpha_beta_gamma_epsilon"]
    # Two shared tokens of six → Jaccard 0.33, under it.
    under = ["alpha_beta_one_two_three_four", "alpha_beta_five_six_seven_eight"]
    components = run_duplicate_detection([_name(n) for n in over + under])
    pairs = {frozenset(pair[:2]) for comp in components for pair in comp.pairs}
    assert frozenset(over) in pairs
    assert frozenset(under) not in pairs
    assert all(comp.configuration == configuration_fingerprint() for comp in components)


def test_worklist_gate_matches_the_delivered_configuration():
    assert passes_candidate_gate(cosine=DETECTION.cosine_gate, left="a", right="b")
    assert not passes_candidate_gate(
        cosine=DETECTION.cosine_gate - 0.01, left="a", right="b"
    )


def test_worklist_uses_the_delivered_gates():
    """A pair between the delivered gate and the old 0.95 gate is a candidate.

    Lexical overlap is held under 0.6, so only the cosine gate can admit it.
    """
    between = DETECTION.cosine_gate + 0.02
    names = [
        _name("alpha_quantity_one", [1.0, 0.0, 0.0]),
        _name(
            "beta_quantity_two",
            [between, math.sqrt(1 - between**2), 0.0],
        ),
        _name("gamma_quantity_three", [0.7, 0.0, math.sqrt(1 - 0.49)]),
    ]
    identities = {
        (pair["left"], pair["right"]) for pair in build_worklist(names)["other"]
    }
    assert ("alpha_quantity_one", "beta_quantity_two") in identities
    assert not any("gamma_quantity_three" in pair for pair in identities)
    assert (
        lexical_overlap("alpha_quantity_one", "beta_quantity_two")
        < DETECTION.lexical_gate
    )


def test_the_composite_verdict_needs_both_readings():
    assert verdict(0.9, 0.9)
    assert not verdict(DETECTION.name_veto - 0.01, 0.99)
    assert not verdict(0.99, DETECTION.record_threshold - 0.01)
    assert not verdict(None, 0.99)
    assert not verdict(0.99, None)


def test_classify_components_carries_the_delivered_fingerprint(monkeypatch):
    from iter_codex.standard_names import duplicate_detection

    async def stub(pairs, *, model=None, concurrency=12):
        return [
            {
                **pair,
                "name_probability": 0.9,
                "record_probability": 0.9,
                "same_quantity": True,
                "detection_configuration": configuration_fingerprint(),
            }
            for pair in pairs
        ], 0.0

    monkeypatch.setattr(duplicate_detection, "judge_pairs", stub)
    left = _name("alpha_beta_gamma_delta")
    right = _name("alpha_beta_gamma_epsilon")
    components = run_duplicate_detection([left, right])
    assert components
    surviving = asyncio.run(
        duplicate_detection.classify_components(components, [left, right])
    )
    assert surviving
    assert all(comp.configuration == configuration_fingerprint() for comp in surviving)


def test_lexical_overlap_is_the_shared_token_fraction():
    assert lexical_overlap("a_b_c", "a_b_c") == 1.0
    assert lexical_overlap("a_b", "c_d") == 0.0
