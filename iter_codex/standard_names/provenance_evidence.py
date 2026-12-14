"""State the provenance an identity's producing sources evidence.

``StandardName.origin`` records how an identity entered the graph. Two readers
need that answer and neither may invent its own: the reconciliation that
repairs a missing or unearned origin, and the pool rules that decide whether a
name is still a structural scaffold. Both are stated once here, from the
``PRODUCED_NAME`` edges rather than from the scalar they are repairing.
"""

from collections.abc import Iterable

#: Source kinds that record generation from outside the standard-name pipeline.
#: A ``derived`` source is the scaffold's own edge, written when a parent is
#: minted by the structural grammar peel: it evidences that the name exists, not
#: that a source chose it, so it cannot ground a review.
GENERATION_SOURCE_TYPES: frozenset[str] = frozenset({"dd", "signals"})


def derive_origin(source_types: Iterable[str | None]) -> str | None:
    """Return the origin an identity's producing sources evidence, or ``None``.

    A derived source wins over a generation source. The derived edge records
    that the structural grammar peel minted the identity, and a DD path or
    facility signal attached to it afterwards does not contradict that history.
    An identity with neither kind of producer has no evidence of how it entered
    and is left without an origin rather than given a guess.
    """
    kinds = {kind for kind in source_types if kind}
    if "derived" in kinds:
        return "derived"
    if kinds & GENERATION_SOURCE_TYPES:
        return "pipeline"
    return None


def _type_list() -> str:
    return ", ".join(f"'{kind}'" for kind in sorted(GENERATION_SOURCE_TYPES))


def origin_case_cypher(types_variable: str = "source_types") -> str:
    """Render :func:`derive_origin` as a Cypher ``CASE`` over a collected list."""
    return (
        f"CASE WHEN 'derived' IN {types_variable} THEN 'derived' "
        f"WHEN any(kind IN {types_variable} WHERE kind IN [{_type_list()}]) "
        "THEN 'pipeline' ELSE null END"
    )


def has_generation_source_cypher(name: str = "sn") -> str:
    """Return the test that a live generation source produces the name.

    A derived parent's name is a grammar peel and skips name review, but only
    while nothing else produces it: a DD path or signal that actually generates
    the name is something a reviewer can score it against. A stale source
    produces nothing, so it is not evidence.
    """
    return (
        "EXISTS { MATCH (source:StandardNameSource)"
        f"-[:PRODUCED_NAME]->({name}) "
        f"WHERE source.source_type IN [{_type_list()}] "
        "AND coalesce(source.status, '') <> 'stale' }"
    )
