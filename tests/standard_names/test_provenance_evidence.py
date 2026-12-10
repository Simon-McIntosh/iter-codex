"""An identity's origin is recovered from the sources that produced it."""

import pytest

from iter_codex.standard_names.provenance_evidence import (
    GENERATION_SOURCE_TYPES,
    derive_origin,
    has_generation_source_cypher,
    origin_case_cypher,
)


@pytest.mark.parametrize(
    ("source_types", "expected"),
    [
        (["dd"], "pipeline"),
        (["signals"], "pipeline"),
        (["dd", "signals"], "pipeline"),
        (["derived"], "derived"),
        (["derived", "dd"], "derived"),
        ([], None),
        ([None], None),
        (["unknown"], None),
    ],
)
def test_origin_is_derived_from_the_producing_sources(source_types, expected):
    assert derive_origin(source_types) == expected


def test_a_generation_source_recovers_a_pipeline_origin():
    assert GENERATION_SOURCE_TYPES == {"dd", "signals"}
    assert derive_origin(["dd"]) == "pipeline"


def test_no_producing_source_recovers_nothing():
    # An identity with no producer has no evidence of how it entered, and a
    # guess would be indistinguishable from a recorded fact.
    assert derive_origin([]) is None


def test_the_cypher_case_states_the_same_rule_as_the_python_derivation():
    case = origin_case_cypher()
    for kind in GENERATION_SOURCE_TYPES:
        assert f"'{kind}'" in case
    # The derived source keeps precedence over a generation source, exactly as
    # derive_origin applies it.
    assert case.index("'derived' IN") < case.index("THEN 'pipeline'")
    assert case.index("THEN 'derived'") < case.index("THEN 'pipeline'")


def test_the_generation_source_test_requires_a_live_production_edge():
    condition = has_generation_source_cypher("parent")
    assert "PRODUCED_NAME" in condition
    assert "->(parent)" in condition
    assert "'stale'" in condition


def test_the_generation_source_test_only_counts_generation_kinds():
    condition = has_generation_source_cypher()
    for kind in GENERATION_SOURCE_TYPES:
        assert f"'{kind}'" in condition
    assert "'derived'" not in condition.split("WHERE", 1)[1]
