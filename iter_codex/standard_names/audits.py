"""Post-generation audits for standard name candidates.

Six deterministic checks run after ISN validation to catch quality issues
that grammar/pydantic validation alone cannot detect. Each check returns
tagged issue strings (``"audit:<check_name>: <detail>"``) appended to the
candidate's ``validation_issues`` list.

Critical checks (quarantine on failure): latex_def_check, synonym_check,
multi_subject_check.
Non-critical (advisory only): provenance_verb_check, unit_dimension_check,
cocos_specificity_check.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import cache, lru_cache
from typing import Any

import numpy as np

from iter_codex.discovery.base.claims import retry_on_deadlock
from iter_codex.standard_names.unit_audit import (
    QUANTITY_HEADS,
    quantity_of_name,
    units_are_dimensionally_equal,
)

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _isn_process_tokens() -> frozenset[str]:
    """Return the canonical set of process tokens registered in ISN grammar.

    Queried from ``imas_standard_names.grammar.get_grammar_context()`` at runtime
    so the audit stays aligned with whichever ISN release is installed. Any token
    in this set is a legitimate ``due_to_<token>`` target and must not be flagged
    as an adjective by :func:`causal_due_to_check`.
    """
    try:
        from imas_standard_names.grammar import get_grammar_context

        ctx = get_grammar_context()
        for section in ctx.get("vocabulary_sections", []) or []:
            if section.get("segment") == "process":
                return frozenset(section.get("tokens") or ())
    except Exception as exc:  # pragma: no cover - defensive
        logger.debug("Could not load ISN process tokens: %s", exc)
    return frozenset()


@lru_cache(maxsize=1)
def _isn_locus_tokens() -> frozenset[str]:
    """Return the canonical set of locus tokens registered in installed ISN."""
    try:
        from imas_standard_names import get_grammar_context

        context = get_grammar_context()
        registry = (
            context.get("grammar", {}).get("vocabularies", {}).get("locus_registry", {})
        )
        return frozenset(registry)
    except Exception as exc:  # pragma: no cover - defensive
        logger.debug("Could not load ISN locus registry: %s", exc)
    return frozenset()


@lru_cache(maxsize=1)
def _isn_locus_allowed_relations() -> dict[str, tuple[str, ...]]:
    """Return each registered locus's grammar-owned relation choices.

    The registry order is meaningful: its first relation is the canonical
    spelling, while later entries are valid alternatives for other semantics.
    """
    try:
        from imas_standard_names import get_grammar_context

        registry = get_grammar_context()["grammar"]["vocabularies"]["locus_registry"]
        return {
            str(token): tuple(details.get("allowed_relations", ()))
            for token, details in registry.items()
            if isinstance(details, Mapping)
        }
    except Exception as exc:  # pragma: no cover - defensive
        logger.debug("Could not load ISN locus relation choices: %s", exc)
    return {}


@lru_cache(maxsize=1)
def _isn_locus_advisory_aliases() -> dict[str, str]:
    """Return unregistered locus aliases published by ISN's public grammar.

    ``grammar.advisory_aliases`` is grouped by grammar segment.  A mapping is
    locus-relevant when its ``canonical`` target is present in the public locus
    registry.  Filtering by the target avoids duplicating ISN's segment names,
    while filtering aliases that are themselves registered preserves distinct
    public locus concepts.
    """
    try:
        from imas_standard_names import get_grammar_context

        grammar = get_grammar_context()["grammar"]
        registry = grammar["vocabularies"]["locus_registry"]
        aliases: dict[str, str] = {}
        for segment_aliases in grammar["advisory_aliases"].values():
            if not isinstance(segment_aliases, Mapping):
                continue
            for alias, details in segment_aliases.items():
                if alias in registry or not isinstance(details, Mapping):
                    continue
                canonical = details.get("canonical")
                if isinstance(canonical, str) and canonical in registry:
                    aliases[str(alias)] = canonical
        return aliases
    except Exception as exc:  # pragma: no cover - defensive
        logger.debug("Could not load ISN locus advisory aliases: %s", exc)
    return {}


@lru_cache(maxsize=1)
def _isn_locus_relations() -> frozenset[str]:
    """Return locus relation spellings from ISN's public relation matrix."""
    try:
        from imas_standard_names import get_grammar_context

        matrix = get_grammar_context()["grammar"]["locus_relation_matrix"]
        return frozenset(
            relation
            for relations in matrix.values()
            for relation in relations
            if isinstance(relation, str)
        )
    except Exception as exc:  # pragma: no cover - defensive
        logger.debug("Could not load ISN locus relations: %s", exc)
    return frozenset()


@lru_cache(maxsize=1)
def _isn_logarithm_prefix_tokens() -> frozenset[str]:
    """Return ISN unary-prefix operators that explicitly apply a logarithm.

    Operator tokens live outside the segment vocabulary, so the installed
    grammar context is the authority for both membership and attachment kind.
    The lexical predicate identifies the mathematical operation while the
    registry lookup prevents codex from carrying a second operator list.  An
    empty result is an API drift signal rather than permission to disable the
    audit silently.
    """
    from imas_standard_names import get_grammar_context

    operators = get_grammar_context()["grammar"]["vocabularies"]["operators"]
    tokens = frozenset(
        str(token)
        for token, definition in operators.items()
        if isinstance(definition, Mapping)
        and definition.get("kind") == "unary_prefix"
        and "logarithm" in str(token).split("_")
    )
    if not tokens:
        raise RuntimeError(
            "ISN grammar exposes no logarithm unary-prefix operator; "
            "update the audit for the authoritative operator semantics"
        )
    return tokens


@lru_cache(maxsize=1)
def _logarithmic_unit_symbols() -> frozenset[str]:
    """Return canonical symbols backed by logarithmic Pint converters.

    Dimensionality cannot identify these units because a logarithmic level is
    commonly dimensionless.  Pint's converter metadata is the unit authority
    that distinguishes logarithmic units from multiplicative and offset units.
    """
    from iter_codex.units import unit_registry
    from iter_codex.units.dd_unit_exceptions import canonical_or_none

    symbols: set[str] = set()
    for spelling, definition in unit_registry._units.items():
        converter = getattr(definition, "converter", None)
        if not converter or not getattr(converter, "is_logarithmic", False):
            continue
        canonical = canonical_or_none(str(spelling))
        if canonical is not None:
            symbols.add(canonical)
    return frozenset(symbols)


#: Parse fields that prove field-evaluation structure on their own: a species,
#: population or orbit class only qualifies a quantity that is evaluated
#: somewhere.
_EVALUATED_QUANTITY_FIELDS = ("subject", "population", "orbit")

#: Parse fields carrying an axis token.  An axis proves field-evaluation
#: structure only when it projects the quantity itself.
_AXIS_FIELDS = ("component", "coordinate")


@lru_cache(maxsize=1)
def _isn_directional_extent_bases() -> frozenset[str]:
    """Return registered bases whose lexical head denotes path length.

    A component prefix on one of these scalar bases selects the direction in
    which an intrinsic extent is measured; it does not turn the extent into a
    field evaluated at its locus.  The token universe comes from ISN's public
    grammar context so new compound length bases inherit the same semantics
    without a codex-owned vocabulary table.
    """
    try:
        from imas_standard_names import get_grammar_context

        sections = get_grammar_context().get("vocabulary_sections", ())
        physical_bases = next(
            section.get("tokens", ())
            for section in sections
            if section.get("segment") == "physical_base"
        )
        return frozenset(
            str(token)
            for token in physical_bases
            if str(token).split("_")[-1] == "length"
        )
    except (StopIteration, TypeError, AttributeError) as exc:
        logger.debug("Could not derive ISN directional extent bases: %s", exc)
        return frozenset()


def _has_field_evaluation_structure(name: str) -> bool:
    """Return whether public parse fields prove a quantity is field-like.

    ISN currently publishes the geometry-vs-position distinction but does not
    classify every physical base as an evaluated field or an intrinsic
    property.  Subject and population qualifiers are nevertheless unambiguous
    field-evaluation structure.  An axis token proves the same only when it
    projects a physical quantity: a coordinate carrier locates the locus
    itself, while a component of a scalar extent selects the direction in
    which that intrinsic geometry is measured.  Reading those public parse
    fields preserves a conservative deterministic gate without copying either
    the physical-base or qualifier vocabularies into codex.

    A section-plane token does not project the quantity.  It names the plane a
    scalar geometric extent is taken in, which is an intrinsic property of the
    object that bounds it — the same reading already applied to an entity locus,
    where ``poloidal_plane_cross_sectional_area_of_rogowski_coil`` passes
    unflagged.
    """
    try:
        from imas_standard_names.grammar import parse_standard_name

        parsed = parse_standard_name(name)
    except Exception:
        return False
    if any(
        getattr(parsed, field, None) is not None for field in _EVALUATED_QUANTITY_FIELDS
    ):
        return True
    if getattr(parsed, "section_plane", None) is not None:
        return False
    if getattr(parsed, "geometric_base", None) is not None:
        return False
    if getattr(parsed, "physical_base", None) in _isn_directional_extent_bases():
        return False
    return any(getattr(parsed, field, None) is not None for field in _AXIS_FIELDS)


# Checks whose failure demotes to quarantined
CRITICAL_CHECKS = frozenset(
    {
        "latex_def_check",
        "synonym_check",
        "multi_subject_check",
        "placeholder_check",
        "unit_validity_check",
        "generic_noun_check",
        "tautology_check",
        "spectral_suffix_check",
        "abbreviation_check",
        "name_description_consistency_check",
        "name_unit_consistency_check",
        "representation_artifact_check",
        "causal_due_to_check",
        "implicit_field_check",
        "density_unit_consistency_check",
        "position_coordinate_check",
        "vector_field_component_check",
        "segment_order_check",
        "aggregator_order_check",
        "diamagnetic_component_check",
        "amplitude_of_prefix_check",
        "mode_number_suffix_check",
        "cumulative_prefix_check",
        "pulse_schedule_reference_check",
        "ratio_binary_operator_check",
        "adjacent_duplicate_token_check",
        "semantic_similarity_check",
        "preposition_physical_base_check",
        "canonical_locus_check",
        "description_notation_check",
        "derived_parent_structure_check",
        "logarithmic_unit_prefix_check",
    }
)

# Map from head-noun tokens present in a standard name to the unit(s) they
# imply. Keys are tokens that appear in names; values are sets of acceptable
# units. When the name contains the token but the declared unit is not in the
# expected set, the audit raises a critical failure.
#
# These rules are deliberately conservative — only unambiguous head nouns are
# listed. Ambiguous words (``radiation``, ``field``) are left out because they
# appear across multiple physical dimensions.
_NAME_TOKEN_UNIT_EXPECTATIONS: dict[str, set[str]] = {
    # Energy head noun must be in energy units.
    "energy": {"J", "eV", "keV", "MeV", "GeV"},
    # Power implies a rate of energy delivery.
    "power": {"W", "MW", "kW"},
    # Temperature implies thermal units.
    "temperature": {"eV", "keV", "K"},
    # Pressure implies Pa (or dimensionally equivalent J/m^3).
    "pressure": {"Pa", "kPa", "MPa", "bar", "J.m^-3"},
    # Voltage implies V.
    "voltage": {"V", "kV", "mV"},
    # Angle / rotation implies rad.
    "angle": {"rad", "deg", "sr"},
    # Mass implies kg or u.
    "mass": {"kg", "u"},
    # Frequency implies Hz.
    "frequency": {"Hz", "kHz", "MHz", "GHz", "rad.s^-1", "s^-1"},
    # Quantity heads, judged as a whole through ``quantity_of_name``: a compound
    # head commits to the unit of the whole quantity, so a torque density is not
    # a torque, and the words inside the head are not judged on their own.
    "torque": {"N.m", "J"},
    "torque_density": {"N.m^-2", "Pa.m^-1"},
    # A source rate is a count per unit time, and for a particle channel the
    # count is per unit volume: the grammar's own volumetric-source reading is
    # m^-3.s^-1, so a particle source rate is dimensionally a density rate.
    "source_rate": {"s^-1", "Hz", "m^-3.s^-1"},
    "rate": {"s^-1", "Hz"},
    "energy_flux": {"W.m^-2"},
    "particle_flux": {"s^-1", "m^-2.s^-1"},
}


def _operator_kind(operator: Any) -> str:
    """Return the public IR operator-kind value without importing internals."""
    kind = getattr(operator, "kind", "")
    return str(getattr(kind, "value", kind))


@lru_cache(maxsize=1)
def _temporal_change_operators() -> frozenset[str]:
    """Return operators whose public ISN semantics divide a quantity by time."""
    from imas_standard_names import get_grammar_context

    operators = get_grammar_context()["grammar"]["vocabularies"]["operators"]
    tokens = frozenset(
        str(token)
        for token, definition in operators.items()
        if isinstance(definition, Mapping)
        and "temporal_change" in (definition.get("semantic_effects") or ())
    )
    if not tokens:
        raise RuntimeError(
            "ISN grammar exposes no operator with temporal_change semantics; "
            "unit inference cannot preserve time-derivative dimensions"
        )
    return tokens


@lru_cache(maxsize=1)
def _dimension_preserving_operator_tokens() -> frozenset[str]:
    """Return grammar operators that do not declare a dimensional effect."""
    from imas_standard_names import get_grammar_context

    operators = get_grammar_context()["grammar"]["vocabularies"]["operators"]
    return frozenset(
        str(token)
        for token, definition in operators.items()
        if isinstance(definition, Mapping)
        and definition.get("kind") == "unary_prefix"
        and not definition.get("indexed")
        and not definition.get("semantic_effects")
    )


@lru_cache(maxsize=1)
def _isn_operator_advisory_aliases() -> dict[str, str]:
    """Return retired operator spellings mapped to their registered token.

    ``grammar.advisory_aliases`` is grouped by grammar segment, and an alias is
    operator-relevant when its ``canonical`` target is a registered operator.
    Filtering on the target rather than on the segment name means an alias ISN
    files under any segment heading is still recognised, while skipping aliases
    that are themselves registered preserves distinct operator concepts.

    Retiring an operator to an alias strips the semantics a live name depends
    on: the retired spelling carries no ``semantic_effects``, so an audit that
    reads the name literally sees a quantity with no operator at all.  Reading
    this mapping is how such a name keeps the semantics the grammar still
    publishes for it.
    """
    try:
        from imas_standard_names import get_grammar_context

        grammar = get_grammar_context()["grammar"]
        operators = grammar["vocabularies"]["operators"]
        aliases: dict[str, str] = {}
        for segment_aliases in grammar["advisory_aliases"].values():
            if not isinstance(segment_aliases, Mapping):
                continue
            for alias, details in segment_aliases.items():
                if alias in operators or not isinstance(details, Mapping):
                    continue
                canonical = details.get("canonical")
                if isinstance(canonical, str) and canonical in operators:
                    aliases[str(alias)] = canonical
        return aliases
    except Exception as exc:  # pragma: no cover - defensive
        logger.debug("Could not load ISN operator advisory aliases: %s", exc)
        return {}


def resolve_retired_operator_spellings(name: str) -> str:
    """Rewrite retired operator spellings in *name* to their registered token.

    Substitution is whole-token: an alias matches only between underscore
    boundaries, so a word that merely contains it as a substring is untouched.
    Longer aliases are tried first so a multi-token alias is not consumed
    piecemeal by one of its own tokens.  A spelling the grammar publishes no
    alias for is returned unchanged, which is what keeps an unknown prefix
    refused rather than silently admitted.
    """
    aliases = _isn_operator_advisory_aliases()
    if not name or not aliases:
        return name
    for alias in sorted(aliases, key=len, reverse=True):
        name = re.sub(
            rf"(?:(?<=^)|(?<=_)){re.escape(alias)}(?=_|$)", aliases[alias], name
        )
    return name


@lru_cache(maxsize=1)
def _registered_operator_tokens() -> frozenset[str]:
    """Return the complete public ISN operator-token vocabulary."""
    from imas_standard_names import get_grammar_context

    operators = get_grammar_context()["grammar"]["vocabularies"]["operators"]
    return frozenset(str(token) for token in operators)


def _ir_physical_quantity_signature(ir: Any) -> tuple[Any, ...] | None:
    """Return the public IR identity that determines a quantity's dimensions.

    Qualifiers, loci, mechanisms, and projections specialize where or for what
    a physical quantity is evaluated without changing the identity of its
    physical base. Operators remain part of the signature because they can
    transform dimensions.
    """
    base = getattr(ir, "base", None)
    base_token = str(getattr(base, "token", "") or "")
    base_kind = getattr(base, "kind", "")
    base_kind = str(getattr(base_kind, "value", base_kind) or "")
    if not base_token or not base_kind:
        return None

    operator_signatures: list[tuple[Any, ...]] = []
    for operator in list(getattr(ir, "operators", ()) or ()):
        kind = _operator_kind(operator)
        op = str(getattr(operator, "op", "") or "")
        if not kind or not op:
            return None
        if kind == "unary_prefix" and op in _dimension_preserving_operator_tokens():
            continue
        args = list(getattr(operator, "args", ()) or ())
        argument_signatures: list[tuple[Any, ...]] = []
        for argument in args:
            signature = _ir_physical_quantity_signature(argument)
            if signature is None:
                return None
            argument_signatures.append(signature)
        operator_signatures.append((kind, op, tuple(argument_signatures)))

    return base_kind, base_token, tuple(operator_signatures)


@lru_cache(maxsize=1024)
def _parse_audit_ir(name: str) -> Any:
    """Parse one canonical name once for all structure-aware audits.

    Retired operator spellings are resolved to their registered token first, so
    every structure-aware audit judges the semantics the grammar still
    publishes for the name instead of failing to parse it and falling back to a
    reading in which the operator is absent.
    """
    from iter_codex.standard_names.grammar_adapter import parse_canonical_name

    return parse_canonical_name(resolve_retired_operator_spellings(name)).ir


@cache
def _registered_compounds_containing(token: str) -> tuple[str, ...]:
    """Return public grammar compounds containing one lexical token."""
    from iter_codex.standard_names.segments import grammar_token_index

    return tuple(
        sorted(
            (
                compound
                for compound in grammar_token_index()
                if "_" in compound and token in compound.split("_")
            ),
            key=len,
            reverse=True,
        )
    )


def _without_compounds(name: str, compounds: tuple[str, ...]) -> str:
    """Replace exact registered compounds with stable lexical atoms."""
    working = f"_{name}_"
    for index, compound in enumerate(compounds):
        working = working.replace(f"_{compound}_", f"_registeredcompound{index}_")
    return working.strip("_")


def _nonbase_field_compounds(ir: Any) -> tuple[str, ...]:
    """Return parsed qualifier and locus compounds that use ``field``."""
    candidates = [
        str(getattr(qualifier, "token", "") or "")
        for qualifier in list(getattr(ir, "qualifiers", ()) or ())
    ]
    locus = getattr(ir, "locus", None)
    candidates.append(str(getattr(locus, "token", "") or ""))
    return tuple(
        token for token in candidates if "_" in token and "field" in token.split("_")
    )


def _unit_dimensions(units: set[str]) -> set[str] | None:
    """Return Pint dimensionalities for canonical unit spellings."""
    from iter_codex.units import unit_registry
    from iter_codex.units.dd_unit_exceptions import canonical_or_none

    dimensions: set[str] = set()
    for unit in units:
        if unit.strip().lower() in {"1", "dimensionless", "-", "none"}:
            dimensions.add("dimensionless")
            continue
        canonical = canonical_or_none(unit)
        if canonical is None:
            return None
        try:
            dimensions.add(str(unit_registry.Quantity(1, canonical).dimensionality))
        except Exception:
            return None
    return dimensions


def _dimension_container(dimension: str) -> Any:
    """Parse one stored dimensionality, including Pint's empty dimension."""
    from iter_codex.units import unit_registry

    expression = "" if dimension == "dimensionless" else dimension
    return unit_registry.get_dimensionality(expression)


def _dimensions_overlap(left: set[str], right: set[str]) -> bool:
    """Return whether either set contains a Pint-equivalent dimensionality."""
    try:
        left_dimensions = [_dimension_container(dimension) for dimension in left]
        right_dimensions = [_dimension_container(dimension) for dimension in right]
    except Exception:
        return False
    return any(
        left_dimension == right_dimension
        for left_dimension in left_dimensions
        for right_dimension in right_dimensions
    )


#: Dimensionality comparison is read by the docs gate, which judges whether a
#: documented unit agrees with an audit finding. It needs the same canonical
#: spellings and Pint parsing the audit uses, so a second implementation would
#: disagree with the finding it is checking.
unit_dimensions = _unit_dimensions
dimension_container = _dimension_container
dimensions_overlap = _dimensions_overlap


def _dimension_sets_equivalent(left: set[str], right: set[str]) -> bool:
    """Return whether two alternatives describe the same dimension choices."""
    return all(_dimensions_overlap({dimension}, right) for dimension in left) and all(
        _dimensions_overlap({dimension}, left) for dimension in right
    )


def _per_time_dimensions(dimensions: set[str]) -> set[str] | None:
    """Divide dimensionalities by time through the shared Pint registry."""
    from iter_codex.units import unit_registry

    transformed: set[str] = set()
    for dimension in dimensions:
        try:
            # Pint accepts a dimensionality expression as a UnitsContainer,
            # so this remains dimensional algebra rather than a unit alias.
            parsed = _dimension_container(dimension)
            transformed.add(str(parsed / unit_registry.second.dimensionality))
        except Exception:
            return None
    return transformed


def _quotient_dimensions(
    numerators: set[str], denominators: set[str]
) -> set[str] | None:
    """Infer a quotient only when operand dimension alternatives are decisive."""

    if not numerators or not denominators:
        return None
    if _dimension_sets_equivalent(numerators, denominators):
        return {"dimensionless"}
    if _dimensions_overlap(numerators, denominators):
        return None
    if len(numerators) != 1 or len(denominators) != 1:
        return None

    try:
        numerator_dims = _dimension_container(next(iter(numerators)))
        denominator_dims = _dimension_container(next(iter(denominators)))
        return {str(numerator_dims / denominator_dims)}
    except Exception:
        return None


def _ir_unit_dimensions(ir: Any) -> tuple[set[str] | None, bool]:
    """Infer an IR expression's dimensions and whether an operator transformed it.

    Only semantics that the audit can prove are handled. Unknown operators make
    the caller retain the established lexical audit, so a grammar extension
    cannot silently weaken admission.
    """
    base = str(getattr(getattr(ir, "base", None), "token", "") or "").lower()
    expected_units: set[str] = set()
    for token, units in _NAME_TOKEN_UNIT_EXPECTATIONS.items():
        # The terminal head is the base's dimensional meaning. A mapped word
        # elsewhere in a compound is only a modifier: energy_confinement_time,
        # energy_flux, energy_source, and energy_diffusivity do not carry the
        # dimensionality of energy. heating_power does carry power because
        # power is its terminal semantic head.
        if base == token or base.endswith(f"_{token}"):
            expected_units.update(units)
    dimensions = _unit_dimensions(expected_units) if expected_units else None
    transformed = False

    # The public IR documents operators outermost-first, so dimensional
    # evaluation proceeds from the innermost application outwards.
    for operator in reversed(list(getattr(ir, "operators", ()) or ())):
        kind = _operator_kind(operator)
        op = str(getattr(operator, "op", ""))
        if kind == "binary":
            if op not in {"difference", "ratio"}:
                return None, False
            args = list(getattr(operator, "args", ()) or ())
            if len(args) != 2:
                return None, False
            if op == "ratio":
                left_signature = _ir_physical_quantity_signature(args[0])
                right_signature = _ir_physical_quantity_signature(args[1])
                if left_signature is not None and left_signature == right_signature:
                    dimensions = {"dimensionless"}
                    transformed = True
                    continue
            left, _left_transformed = _ir_unit_dimensions(args[0])
            right, _right_transformed = _ir_unit_dimensions(args[1])
            if left is None or right is None:
                return None, False
            if op == "difference":
                dimensions = {
                    left_dimension
                    for left_dimension in left
                    if _dimensions_overlap({left_dimension}, right)
                }
            else:
                dimensions = _quotient_dimensions(left, right)
                if dimensions is None:
                    return None, False
            transformed = True
        elif kind == "unary_prefix" and op in _temporal_change_operators():
            if dimensions is None:
                return None, False
            dimensions = _per_time_dimensions(dimensions)
            if dimensions is None:
                return None, False
            transformed = True
        else:
            return None, False
    return dimensions, transformed


def _structured_unit_consistency_issues(name: str, unit: str) -> list[str] | None:
    """Audit dimensions implied by a losslessly parsed physical expression.

    ``None`` means the name failed to parse, so callers preserve the legacy
    lexical behavior for old non-canonical identities.  A parsed expression
    whose physical base or operator has no encoded dimensional semantics makes
    no claim: the audit cannot turn a modifier word into a dimensional head.
    """
    try:
        ir = _parse_audit_ir(name)
        dimensions, transformed = _ir_unit_dimensions(ir)
    except (TypeError, ValueError):
        return None
    if not transformed:
        if list(getattr(ir, "operators", ()) or ()):
            return None
        if dimensions is None:
            return []
        # Simple dimensional heads retain the stricter spelling-aware legacy
        # policy: Pint correctly treats angles as dimensionless, but bare
        # ``1`` is not an accepted declaration for an angle identity.
        return None
    if dimensions is None:
        return []
    if not dimensions:
        return [
            "audit:name_unit_consistency_check: binary operator operands "
            f"in name '{name}' imply incompatible dimensionalities"
        ]
    if not unit:
        if _dimension_sets_equivalent(dimensions, {"dimensionless"}):
            return [
                "audit:name_unit_consistency_check: operator expression "
                f"in name '{name}' is dimensionless but unit is absent"
            ]
        return None
    candidate_dimensions = _unit_dimensions({unit})
    if candidate_dimensions is None:
        return None
    if _dimensions_overlap(candidate_dimensions, dimensions):
        return []
    subject = "operator expression" if transformed else "physical base"
    return [
        f"audit:name_unit_consistency_check: {subject} "
        f"in name '{name}' implies dimensionality {sorted(dimensions)} "
        f"but unit='{unit}' has dimensionality {sorted(candidate_dimensions)}"
    ]


# Single-token names that are too generic to be self-describing standard names.
# A standard name must convey its meaning without requiring source-path context.
_GENERIC_NOUN_NAMES = frozenset(
    {
        "geometry",
        "data",
        "value",
        "quantity",
        "parameter",
        "coefficient",
        "coefficients",
        "element",
        "elements",
        "object",
        "objects",
        "node",
        "nodes",
        "index",
        "measure",
        "type",
        "name",
        "label",
        "status",
        "flag",
        "mode",
        "state",
        "version",
        "identifier",
        "metadata",
    }
)

# Regex patterns for tautological preposition chains.
# A name like "radial_position_of_reference_position" is wrong — "position_of_*_position"
# repeats the head noun. Similarly "component_of_*_component".
_TAUTOLOGY_HEADS = (
    "position",
    "component",
    "coordinate",
    "angle",
    "distance",
    "radius",
    "height",
    "width",
    "length",
)

# Tokens that indicate an unfilled prompt placeholder leaked through.
# Matches bracketed tokens containing these words anywhere in documentation/description.
_PLACEHOLDER_TOKENS = frozenset(
    {
        "condition",
        "specific condition",
        "specific physical condition",
        "quantity",
        "value",
        "unit",
        "placeholder",
        "todo",
        "fill in",
        "tbd",
    }
)

# Non-unit tokens that indicate an invalid unit expression — these are
# shape-related or semantic labels that should never appear in a unit string.
_INVALID_UNIT_TOKENS = frozenset(
    {
        "dimension",
        "rank",
        "fourier",
        "component",
        "coefficient",
        "shape",
        "index",
        "tbd",
        "n/a",
    }
)

# Provenance verbs that should not appear in standard names
_PROVENANCE_VERBS = frozenset(
    {"measured", "reconstructed", "fitted", "computed", "calculated"}
)

# Minimal unit → expected description noun mapping
_UNIT_NOUN_MAP: dict[str, set[str]] = {
    "m": {
        "position",
        "length",
        "distance",
        "radius",
        "height",
        "width",
        "displacement",
        "coordinate",
        "separation",
        "shift",
        "offset",
        "circumference",
        "perimeter",
        "major",
        "minor",
        "elongation",
    },
    "eV": {
        "temperature",
        "energy",
        "thermal",
        "potential",
        "ionization",
        "ionisation",
        "work function",
        "binding",
    },
    "K": {
        "temperature",
        "thermal",
    },
    "A": {
        "current",
    },
    "Pa": {
        "pressure",
    },
    "T": {
        "magnetic",
        "field",
    },
    "Wb": {
        "flux",
        "magnetic",
    },
    "V": {
        "voltage",
        "potential",
        "electric",
        "loop",
    },
    "W": {
        "power",
        "heating",
        "radiation",
        "radiated",
    },
    "m^-3": {
        "density",
        "concentration",
    },
    "s": {
        "time",
        "duration",
        "confinement",
        "period",
    },
    "rad": {
        "angle",
        "phase",
        "rotation",
        "toroidal",
        "poloidal",
    },
    "m^2": {
        "area",
        "cross",
        "section",
        "surface",
    },
    "m^3": {
        "volume",
    },
}

# Definition-indicator words for latex symbol definitions.
# Single words use \b word-boundary regex; multi-word phrases use substring match.
_DEFINITION_WORDS_SINGLE = frozenset(
    {"is", "are", "denotes", "represents", "where", "defined", "being"}
)
_DEFINITION_PHRASES = frozenset({"given by", "expressed as", "known as"})

# Pre-compiled word-boundary pattern for single definition words
_DEF_WORD_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(w) for w in _DEFINITION_WORDS_SINGLE) + r")\b"
)


def latex_def_check(candidate: dict[str, Any]) -> list[str]:
    """Check that every LaTeX symbol in documentation has a definition.

    Scans ``documentation`` for ``$...$`` groups and verifies each unique
    symbol has at least one definition sentence (heuristic: a sentence
    within 2 sentences of first occurrence containing the symbol, plus
    a definition-indicator word or a unit in brackets).
    """
    issues: list[str] = []
    doc = candidate.get("documentation") or ""
    if not doc:
        return issues

    # Find all inline math groups $...$  (not display $$...$$)
    # First remove display math to avoid double-matching
    doc_no_display = re.sub(r"\$\$[^$]+\$\$", " ", doc)
    symbols = set(re.findall(r"\$([^$]+)\$", doc_no_display))

    if not symbols:
        return issues

    # Split into sentences
    sentences = re.split(r"(?<=[.!?])\s+", doc)

    for sym in symbols:
        # Skip very short fragments like single digits or operators
        sym_stripped = sym.strip()
        if len(sym_stripped) <= 1 and not sym_stripped.isalpha():
            continue

        # Skip pure numeric LaTeX like 10^{21}, 10^{-19}, 2.5\times10^{19}
        # — these are numeric magnitudes/exponents, not symbolic variables
        # requiring definition.
        if re.fullmatch(
            r"[\d.\-+]+(?:\s*\\times\s*)?1?0?\^?\{?-?\d+\}?|\d+(?:\.\d+)?|"
            r"1?0?\^\{?-?\d+\}?|\\times|\\cdot",
            sym_stripped,
        ):
            continue
        # Also skip if it's just a number followed by an exponent group
        if re.fullmatch(r"1?0?\s*\^\s*\{[-\d]+\}", sym_stripped):
            continue
        if re.fullmatch(r"\d+\^\{?-?\d+\}?", sym_stripped):
            continue

        # Skip universal physics / math constants that are self-evident:
        # \pi, 2\pi, \pi/2, \alpha, \beta, \gamma, \mu_0, \epsilon_0,
        # \hbar, c, e, k_B (optionally with a numeric scalar prefix or
        # simple rational factor). These need no definition sentence.
        if re.fullmatch(
            r"(?:\d+(?:\.\d+)?\s*)?"  # optional numeric coefficient
            r"(?:\\pi|\\alpha|\\beta|\\gamma|\\delta|\\epsilon|\\mu|"
            r"\\lambda|\\sigma|\\tau|\\omega|\\Omega|"
            r"\\mu_0|\\mu_\{0\}|\\epsilon_0|\\epsilon_\{0\}|\\hbar|"
            r"k_B|k_\{B\})"
            r"(?:\s*/\s*\d+)?",  # optional /N divisor
            sym_stripped,
        ):
            continue

        # Find first occurrence sentence index
        first_idx = None
        for i, sent in enumerate(sentences):
            if f"${sym}$" in sent or f"${sym_stripped}$" in sent:
                first_idx = i
                break

        if first_idx is None:
            continue

        # Check nearby sentences (within 2) for definition
        found_def = False
        window = sentences[max(0, first_idx - 1) : first_idx + 3]
        for sent in window:
            sent_lower = sent.lower()
            # Check for definition words near the symbol (word-boundary match)
            has_def_word = bool(_DEF_WORD_RE.search(sent_lower)) or any(
                p in sent_lower for p in _DEFINITION_PHRASES
            )
            # A `name:` link binds the symbol to a catalog quantity — a valid
            # identity, whether or not a definition verb is also present.
            has_name_link = "name:" in sent_lower
            # A bare unit is NOT a definition: it states the symbol's dimension,
            # not which quantity it denotes. The primary quantity's unit is the
            # structured `unit` field and a linked quantity carries its own unit
            # via its link, so a unit in prose is redundant — never the thing
            # that makes a symbol "defined".
            if has_def_word or has_name_link:
                found_def = True
                break

        if not found_def:
            issues.append(
                f"audit:latex_def_check: symbol ${sym}$ lacks a definition sentence"
            )

    return issues


# Units have no place in documentation prose: a unit states a symbol's
# dimension, not which quantity it denotes. A quantity's unit is the
# authoritative structured `unit` field, and a linked auxiliary quantity
# carries its own unit via its `name:` link — so a unit in prose is redundant
# and drift-prone. Detection is tuned for high precision (validated 432/2100
# accepted docs, no false positives on a sample): a `\mathrm{}` group counts
# only when it is a unit EXPRESSION (an exponent, or a `\,`/`\cdot` product),
# never a bare alpha label subscript (`\mathrm{rad}` = "radiated",
# `\mathrm{axis}`, `\mathrm{eff}`).
# "with unit(s)" / "in units of" — but NOT "with unit normal/vector", a
# unit-LENGTH geometric vector (`with unit normal $\hat{n}$`), not a physical
# unit.
_UNIT_EXPLICIT_RE = re.compile(
    r"\bwith units?\b(?!\s+(?:normal|vector))|\bin units of\b", re.IGNORECASE
)
_UNIT_IN_RE = re.compile(
    r"\bin\s+\$?\\?(?:mathrm\{)?(?:T|Wb|Pa|eV|K|sr|Hz|mol|rad|Gy|Sv)\b"
)
# A NEGATIVE exponent on a unit letter (m^{-3}, s^{-1}, kg^-1) is almost always
# a unit; a POSITIVE one (m^2, c^2) is usually a physics variable (mass², c²),
# so require the minus sign to avoid flagging equation variables.
_UNIT_EXP_RE = re.compile(r"\b(?:m|s|A|kg|mol|cd|K)\s*\^\s*\{?-\s*\d")
_MATHRM_GROUP_RE = re.compile(r"\\mathrm\{([^}]*)\}")
# A \mathrm{} group is a unit expression only when it carries an EXPONENT
# (`m^{-3}`, `kg\,m^{-1}\,s^{-2}`). A bare `\,` product just joins label words
# (`\mathrm{th\,ion}`, `\mathrm{wave\,beam}`, `\mathrm{gas\,inj}`) — not a unit.
_UNIT_INNER_RE = re.compile(r"\^")


def symbol_units_check(candidate: dict[str, Any]) -> list[str]:
    """Flag any unit token in documentation prose (ADVISORY).

    Documentation must define quantities and symbols by identity, never by
    unit. This is the enforcement + campaign-selection side of that policy: it
    is NOT in ``CRITICAL_CHECKS``, so it flags and feeds the ``audit:symbol_units``
    cleanup selector without quarantining an otherwise-valid name.
    """
    doc = candidate.get("documentation") or ""
    if not doc:
        return []
    hit: str | None = None
    if _UNIT_EXPLICIT_RE.search(doc):
        hit = "with unit / in units of"
    elif _UNIT_IN_RE.search(doc):
        hit = "in <unit>"
    elif _UNIT_EXP_RE.search(doc):
        hit = "unit exponent (e.g. m^-3, s^-1)"
    else:
        for inner in _MATHRM_GROUP_RE.findall(doc):
            if _UNIT_INNER_RE.search(inner):
                hit = r"\mathrm{} unit expression"
                break
    if hit is None:
        return []
    return [
        f"audit:symbol_units_check: unit token in documentation prose ({hit}) — "
        "units belong to the structured unit field, not the documentation"
    ]


def description_notation_check(candidate: dict[str, Any]) -> list[str]:
    """Descriptions must be plain Unicode text — no LaTeX/math markup.

    A ``$`` math delimiter or a backslash (a LaTeX command such as ``\\phi``,
    or a stranded backslash left by a half-converted Greek symbol ``\\φ``) in
    the ``description`` is a convention violation that must never reach the
    catalog. Firing here is a critical failure, so the name is quarantined
    even if the description normalizer missed an edge case. ``documentation``
    legitimately carries LaTeX and is not checked.
    """
    desc = candidate.get("description") or ""
    if "$" in desc or "\\" in desc:
        return [
            "audit:description_notation_check: description contains math "
            "markup ('$' or backslash); descriptions must be plain Unicode "
            "text (LaTeX belongs in the documentation field)"
        ]
    return []


# Time-derivative / rate-of-change markers that, when present in a
# description, require the name to carry an explicit tendency/change marker.
# Otherwise the name (a base quantity) contradicts the description (a rate).
_RATE_DESC_PATTERNS = (
    "instantaneous change",
    "instantaneous signed change",
    "rate of change",
    "time derivative",
    "time rate of change",
    "signed change in",
    "temporal derivative",
    "per unit time",
)

# Name prefixes/tokens that legitimately describe a rate/change quantity.
_RATE_NAME_MARKERS = (
    "tendency_of_",
    "change_in_",
    "rate_of_change_of_",
    "time_derivative_of_",
)


def description_verb_drift_check(candidate: dict[str, Any]) -> list[str]:
    """Flag name/description verb drift on rate-type paths.

    If a description claims the quantity is a time derivative or rate of
    change but the name lacks a rate marker (``tendency_of_``,
    ``change_in_``, ``rate_of_change_of_``), the name is mis-labelled as
    a base quantity. This is a critical mismatch that invites downstream
    misuse.

    Conversely, avoid the awkward literal prefix ``instant_change_`` in
    names — prefer ``change_in_`` or ``tendency_of_``. Names starting
    with ``instant_change_`` are also flagged.
    """
    issues: list[str] = []
    name = (
        str(candidate.get("id") or candidate.get("standard_name") or "").strip().lower()
    )
    description = str(candidate.get("description") or "").lower()

    if not name or not description:
        return issues

    # Guard: names starting with "instant_change_" or "instantaneous_change_"
    # should be replaced with "change_in_" or "tendency_of_".
    if name.startswith(("instant_change_", "instantaneous_change_")):
        issues.append(
            "audit:description_verb_drift_check: name begins with "
            f"'{name.split('_')[0]}_change_'; prefer 'change_in_' or "
            "'tendency_of_'"
        )
        return issues

    has_rate_desc = any(pat in description for pat in _RATE_DESC_PATTERNS)
    if not has_rate_desc:
        return issues

    # Flux quantities inherently describe flow rates — "per unit time" in
    # their description is definitional, not a verb drift indicator.
    # Only flag when strong rate language is used (time derivative, rate of change).
    _STRONG_RATE_PATTERNS = (
        "instantaneous change",
        "instantaneous signed change",
        "rate of change",
        "time derivative",
        "time rate of change",
        "temporal derivative",
    )
    has_strong_rate = any(pat in description for pat in _STRONG_RATE_PATTERNS)
    if not has_strong_rate and "_flux" in name:
        return issues  # "per unit time" in flux description is not verb drift

    has_rate_name = any(marker in name for marker in _RATE_NAME_MARKERS)
    if not has_rate_name:
        issues.append(
            "audit:description_verb_drift_check: description implies a "
            "rate/time-derivative but name lacks 'tendency_of_', "
            "'change_in_', or 'rate_of_change_of_' marker"
        )
    return issues


# Structural dimensionality tags leaked from DD data-type metadata that
# should not appear in human-readable descriptions.
_STRUCTURAL_DIM_RE = re.compile(r"\b([0-3])[dD]\b")

# Contexts where "2D"/"3D" is a valid physics descriptor, not a storage tag
_PHYSICS_DIM_CONTEXT_RE = re.compile(
    r"\b[0-3][dD]\s+"
    r"(?:poloidal|toroidal|equilibrium|magnetic|plasma|field|geometry|space"
    r"|grid|mesh|domain|cross[- ]section|plane|surface|volume|configuration)",
    re.IGNORECASE,
)


def structural_dim_tag_check(candidate: dict[str, Any]) -> list[str]:
    """Flag descriptions that echo DD data-type dimensionality tags.

    Tokens like ``1D``, ``2D``, ``3D`` in a description are a leak from
    the DD data type (``FLT_1D`` etc.) rather than a physically meaningful
    descriptor. However, physics-geometry usage like "2D poloidal plane"
    or "3D equilibrium" is valid and not flagged.
    """
    issues: list[str] = []
    description = str(candidate.get("description") or "")
    for match in _STRUCTURAL_DIM_RE.finditer(description):
        # A physics phrase exempts only the dimensionality token that begins it.
        # Another storage-rank token elsewhere in the description still fails.
        if _PHYSICS_DIM_CONTEXT_RE.match(description, match.start()):
            continue
        issues.append(
            f"audit:structural_dim_tag_check: description contains "
            f"storage-shape tag '{match.group(0)}' (remove or rephrase "
            "in terms of the physical quantity)"
        )
        break
    return issues


def provenance_verb_check(
    candidate: dict[str, Any], source_path: str | None = None
) -> list[str]:
    """Check that name contains no provenance verbs unless source path does too.

    Standard names should describe the physical quantity, not how it was
    obtained. Words like ``measured``, ``reconstructed`` are only allowed
    when the source DD path itself contains that word.
    """
    issues: list[str] = []
    name = candidate.get("id") or candidate.get("standard_name") or ""
    tokens = set(name.split("_"))
    source_tokens = set((source_path or "").replace("/", "_").split("_"))

    for verb in _PROVENANCE_VERBS:
        if verb in tokens and verb not in source_tokens:
            issues.append(
                f"audit:provenance_verb_check: name contains '{verb}' "
                f"but source path does not"
            )

    return issues


def synonym_check(
    candidate: dict[str, Any],
    existing_sns_in_domain: list[dict[str, Any]],
    *,
    same_unit_only: bool = True,
    threshold: float = 0.92,
    inclusive: bool = False,
) -> list[str]:
    """Flag near-duplicate names above the requested cosine threshold.

    Compares the candidate's description embedding against precomputed
    embeddings of existing SNs. Defaults retain the audit's strict >0.92,
    same-unit comparison.
    """
    issues: list[str] = []
    for existing, cosine in _synonym_matches(
        candidate,
        existing_sns_in_domain,
        same_unit_only=same_unit_only,
        threshold=threshold,
        inclusive=inclusive,
    ):
        name = existing.get("name") or existing.get("id") or ""
        units = (
            f"same unit={candidate.get('unit')}"
            if same_unit_only
            else f"candidate unit={candidate.get('unit')}, existing unit={existing.get('unit')}"
        )
        issues.append(
            f"audit:synonym_check: cosine={cosine:.3f} with existing '{name}' ({units})"
        )
    return issues


def _synonym_matches(
    candidate: dict[str, Any],
    existing_sns_in_domain: list[dict[str, Any]],
    *,
    same_unit_only: bool = True,
    threshold: float = 0.92,
    inclusive: bool = False,
) -> list[tuple[dict[str, Any], float]]:
    """Return the audit's matching names and unrounded cosine values."""
    matches: list[tuple[dict[str, Any], float]] = []
    if not existing_sns_in_domain:
        return matches

    cand_name = candidate.get("id") or candidate.get("standard_name") or ""
    # User invariant: do NOT coerce missing units to "1"; treat them as
    # unknown so cross-name comparisons cannot be silently performed
    # against a fabricated dimensionless default.
    cand_unit = candidate.get("unit")

    # Get candidate embedding
    cand_embedding = candidate.get("description_embedding")
    if cand_embedding is None:
        return matches

    cand_vec = np.array(cand_embedding, dtype=np.float32)
    cand_norm = np.linalg.norm(cand_vec)
    if cand_norm == 0:
        return matches

    for existing in existing_sns_in_domain:
        ex_name = existing.get("name") or existing.get("id") or ""
        if ex_name == cand_name:
            continue
        ex_unit = existing.get("unit")
        # Skip the comparison if either side has no stored unit — we
        # cannot meaningfully assert duplicate-by-unit when the truth is
        # unknown, and fabricating "1" hides the gap.
        if same_unit_only and (
            cand_unit is None or ex_unit is None or ex_unit != cand_unit
        ):
            continue
        ex_embedding = existing.get("description_embedding")
        if ex_embedding is None:
            continue

        ex_vec = np.array(ex_embedding, dtype=np.float32)
        ex_norm = np.linalg.norm(ex_vec)
        if ex_norm == 0:
            continue

        cosine = float(np.dot(cand_vec, ex_vec) / (cand_norm * ex_norm))
        if cosine > threshold or (inclusive and cosine >= threshold):
            matches.append((existing, cosine))

    return matches


# Public export so sibling modules use a public name for the raw match pairs.
synonym_matches = _synonym_matches


def placeholder_check(candidate: dict[str, Any]) -> list[str]:
    """Detect unfilled prompt placeholders leaking into name/description/documentation.

    Flags bracketed tokens like ``[condition]``, ``[specific physical condition]``,
    ``[quantity]`` — these indicate the LLM copied the prompt's placeholder
    pattern verbatim instead of substituting a concrete value.
    """
    issues: list[str] = []
    name = candidate.get("id") or candidate.get("standard_name") or ""
    description = candidate.get("description") or ""
    documentation = candidate.get("documentation") or ""

    # Match [anything] where the inner text contains a placeholder token
    bracket_pattern = re.compile(r"\[([^\[\]]{1,80})\]")
    for field_name, text in (
        ("name", name),
        ("description", description),
        ("documentation", documentation),
    ):
        if not text:
            continue
        for match in bracket_pattern.finditer(text):
            inner = match.group(1).lower().strip()
            # Skip markdown links [text](url) — these have concrete link text.
            end = match.end()
            if end < len(text) and text[end] == "(":
                continue
            # Only flag when the bracketed content matches a known placeholder
            # token (single words or short phrases).
            for token in _PLACEHOLDER_TOKENS:
                if token in inner:
                    issues.append(
                        f"audit:placeholder_check: unfilled placeholder '[{match.group(1)}]' "
                        f"in {field_name}"
                    )
                    break

    return issues


def unit_validity_check(candidate: dict[str, Any]) -> list[str]:
    """Flag invented / malformed unit expressions.

    Catches units containing semantic labels (e.g. ``m^dimension``, ``Wb*fourier``)
    rather than valid SI symbols. Does not validate unit algebra (left to Pydantic /
    pint); this is a defensive sanity check against LLM hallucinations.

    Also flags DD-upstream quality issues: unit strings containing whitespace
    (prose unit names like ``"Elementary Charge Unit"``) and ``^dimension``
    placeholders that escaped the DD XML without resolution.

    Note:
        The classes of DD-upstream defects catalogued in
        ``config/unit_overrides.yaml`` are remapped at extraction time by
        ``iter_codex.standard_names.unit_overrides.resolve_unit`` — valid
        candidates should no longer reach this audit carrying prose units
        or ``m^dimension`` placeholders. This function is kept as a safety
        net: if either branch below fires in production, it means the
        override YAML (``standard_names/config/unit_overrides.yaml``)
        missed a case and needs a new rule.
    """
    issues: list[str] = []
    raw_unit = (candidate.get("unit") or "").strip()
    unit = raw_unit.lower()
    if not unit or unit in ("1", "dimensionless", "-", "none"):
        return issues

    # C.8: whitespace in unit string → dd_upstream severity
    if re.search(r"\s", raw_unit):
        issues.append(
            f"audit:unit_validity_check: unit '{raw_unit}' contains "
            f"whitespace — prose unit names are not valid SI expressions; "
            f"severity=dd_upstream"
        )
        return issues

    # C.8: ^dimension placeholder → dd_upstream severity
    if "^dimension" in unit:
        issues.append(
            f"audit:unit_validity_check: unit '{raw_unit}' contains "
            f"'^dimension' placeholder — unresolved DD variable; "
            f"severity=dd_upstream"
        )
        return issues

    # Split on unit algebra operators and check each token
    tokens = re.split(r"[\s*/.^()·×]+", unit)
    for tok in tokens:
        if not tok:
            continue
        if tok in _INVALID_UNIT_TOKENS:
            issues.append(
                f"audit:unit_validity_check: unit '{raw_unit}' "
                f"contains non-unit token '{tok}'"
            )
            break
    return issues


def unit_dimension_check(candidate: dict[str, Any]) -> list[str]:
    """Heuristic check that description nouns are consistent with unit.

    Uses a minimal unit→expected-noun-set map; flags when no noun from
    the expected set appears in the description.
    """
    issues: list[str] = []
    unit = candidate.get("unit") or ""
    description = (candidate.get("description") or "").lower()

    if not unit or unit in ("1", "dimensionless", "-") or not description:
        return issues

    # Check all unit keys for a match
    expected_nouns = _UNIT_NOUN_MAP.get(unit)
    if expected_nouns is None:
        return issues

    # Tokenize description
    desc_words = set(re.findall(r"[a-z]+", description))
    if not desc_words & expected_nouns:
        issues.append(
            f"audit:unit_dimension_check: unit='{unit}' but description "
            f"lacks expected terms {sorted(expected_nouns)[:5]}"
        )

    return issues


def name_unit_consistency_check(
    candidate: dict[str, Any], source_path: str | None = None
) -> list[str]:
    """Check that head-noun tokens in the *name* match the declared unit.

    Operates on the name alone (compose is always name-only per ADR-1).
    Catches cases like ``heating_power_due_to_ohmic``
    with unit ``J`` (should be ``W``) or ``neutral_beam_injection_unit_energy``
    with unit ``1`` (should be ``J`` or ``eV``).

    Ignores compound-unit decorations such as ``m^-3.W`` (power density) by
    also accepting units that *contain* an expected unit as a component. The
    failure is raised only when the name asserts a head dimension but the
    declared unit contains no compatible component.

    Normalized (gyrokinetic) quantities are exempt: when the DD source path
    contains ``_norm_`` or the name starts with / contains ``normalized``
    (or ``normalised``), a dimensionless unit is physically correct — the
    normalization divides out physical units.

    Args:
        candidate: Standard name candidate dict.
        source_path: Original DD path (used to detect ``_norm_`` segments).
    """
    issues: list[str] = []
    name = (candidate.get("id") or candidate.get("standard_name") or "").lower()
    raw_unit = candidate.get("unit")
    unit = raw_unit.strip() if isinstance(raw_unit, str) else ""
    if not name:
        return issues
    if unit in ("1", "dimensionless", "-", "none"):
        dimensionless = True
    else:
        dimensionless = False

    # Bypass for normalized/gyrokinetic quantities: a dimensionless unit is
    # physically correct when the quantity has been normalized. Check the DD
    # source path first (authoritative), then fall back to name tokens.
    if dimensionless:
        # DD path contains _norm_ (e.g. moments_norm_gyrocenter/pressure)
        if source_path and "_norm_" in source_path.lower():
            return issues
        # Name starts with or contains normalization marker
        if (
            name.startswith("normalized_")
            or name.startswith("normalised_")
            or "_normalized_" in name
            or "_normalised_" in name
        ):
            return issues

    structured_issues = _structured_unit_consistency_issues(name, unit)
    if structured_issues is not None:
        return structured_issues
    if not unit:
        return issues

    name_tokens = set(re.findall(r"[a-z]+", name))

    # A registered quantity head is judged once, as a whole: the same table
    # entry read through ``quantity_of_name``, so a qualifier inside the head
    # cannot make a torque density answer to the torque expectation.
    quantity = quantity_of_name(name)
    if quantity in QUANTITY_HEADS and unit:
        expected = _NAME_TOKEN_UNIT_EXPECTATIONS.get(quantity) or set()
        if expected and not any(
            units_are_dimensionally_equal(unit, allowed) for allowed in expected
        ):
            if dimensionless:
                issues.append(
                    f"audit:name_unit_consistency_check: name contains "
                    f"'{quantity}' but unit is dimensionless ('{unit}'); "
                    f"expected one of {sorted(expected)}"
                )
            else:
                issues.append(
                    f"audit:name_unit_consistency_check: name contains "
                    f"'{quantity}' but unit='{unit}' is not in expected set "
                    f"{sorted(expected)}"
                )

    # Time-suffix compound names: the head noun is time, not the qualifier
    # token. ``energy_confinement_time``, ``particle_confinement_time``,
    # ``energy_decay_time``, ``current_diffusion_time`` etc. all have time
    # as the dimensional subject; the leading token classifies WHICH
    # characteristic time, not the unit. Unit should be seconds (or a time
    # decoration).
    _TIME_SUFFIX_MARKERS = (
        "_confinement_time",
        "_decay_time",
        "_relaxation_time",
        "_diffusion_time",
        "_lifetime",
        "_dwell_time",
        "_rise_time",
        "_fall_time",
        "_pulse_duration",
        "_pulse_length",
        "_persistence_time",
    )
    if any(marker in name for marker in _TIME_SUFFIX_MARKERS):
        return issues

    for token, expected_units in _NAME_TOKEN_UNIT_EXPECTATIONS.items():
        # A registered quantity head is judged by the branch above, which
        # compares dimensions. Any word of that head — the head itself, or a
        # component of a longer compound such as ``torque`` in
        # ``torque_density`` — belongs to the head and is not judged again by
        # spelling, which would fail the compound's own recorded unit. A head
        # word appearing in a name of another quantity (``temperature`` inside a
        # ratio) is not part of that name's head and is still judged here.
        if (
            token in QUANTITY_HEADS
            and quantity in QUANTITY_HEADS
            and token in quantity.split("_")
        ):
            continue
        if token not in name_tokens:
            continue
        # Skip if name also contains a qualifier that shifts the head noun
        # (e.g. ``power_density`` has token ``power`` but density shifts the
        # unit to ``m^-3.W``).
        if token == "power" and "density" in name_tokens:
            continue
        if token == "energy" and "density" in name_tokens:
            continue
        if token == "angle" and ("offset" in name_tokens or "gradient" in name_tokens):
            continue
        # ``frequency`` as a modifier in compound nouns like
        # ``frequency_sweep_duration`` describes a different concept —
        # the head noun is ``duration`` (unit ``s``), not ``frequency``.
        if token == "frequency" and any(
            t in name_tokens
            for t in ("duration", "period", "sweep", "interval", "delay")
        ):
            continue
        # ``_flux`` shifts the head-noun dimension by time and area:
        # ``energy_flux`` → W.m^-2 (power per area), not energy.
        # ``mass_flux``   → kg.m^-2.s^-1, not mass.
        # ``charge_flux`` → A.m^-2, not charge.
        # The flux variant is too ambiguous (could be particle-flux of an
        # energy-bearing species) for a hard audit; defer to dimensional
        # consistency checks at the description layer.
        if "flux" in name_tokens and token in ("energy", "mass", "voltage"):
            continue
        # ``velocity`` shifts the head noun to a transport velocity:
        # ``energy_velocity_due_to_convection`` → m.s^-1 (convective
        # transport velocity of thermal energy), not energy. Same physics
        # as the ``_convection_velocity`` coefficient exemption below, but
        # covering the grammar-canonical ``velocity ... due_to_<process>``
        # ordering. Momentum is excluded: momentum per unit mass IS a
        # velocity, so that mismatch stays meaningful.
        if "velocity" in name_tokens and token in ("energy", "mass", "charge"):
            continue
        # ``_density`` qualifier already handled for power/energy above; also
        # exempt for mass (mass_density → kg.m^-3) and pressure (rare).
        if token == "mass" and "density" in name_tokens:
            continue
        # ``center_of_mass`` is a reference point (the barycentre), not a mass
        # quantity. The mass token is part of a compound location label, not a
        # dimensional subject. Same for similar location compounds.
        if token == "mass" and "center_of_mass" in name:
            continue
        # ``_source`` / ``_sink`` shift the head noun to a rate-per-volume:
        # ``energy_source`` → W/m^3 (volumetric power density), not energy.
        # ``particle_source`` → m^-3.s^-1, etc. Defer to description-layer
        # dimensional checks.
        if ("source" in name_tokens or "sink" in name_tokens) and token in (
            "energy",
            "power",
            "mass",
            "momentum",
        ):
            continue
        # ``_diffusivity`` / ``_conductivity`` / ``_resistivity`` describe
        # transport coefficients whose units depend on what is being
        # transported, not on the prefix token. ``ion_energy_diffusivity``
        # has m^2/s (kinematic diffusivity) regardless of the ``energy``
        # qualifier — same shape as thermal diffusivity.
        if any(
            coef in name
            for coef in (
                "_diffusivity",
                "_diffusion_coefficient",
                "_conductivity",
                "_conduction_coefficient",
                "_resistivity",
                "_viscosity",
                "_mobility",
                "_convection_coefficient",
                "_convection_velocity",
            )
        ):
            continue
        # _peaking_factor, _profile_factor, _ratio, _fraction names are
        # dimensionless by definition — the head noun (temperature, density)
        # describes the numerator quantity, not the declared unit.
        if any(
            suffix in name
            for suffix in (
                "_peaking_factor",
                "_profile_factor",
                "_ratio",
                "_fraction",
                "_normalized",
                "_normalised",
            )
        ):
            continue
        # Meta-descriptor names: constraint_weight_of_X, exact_flag_of_X,
        # convergence_count_of_X etc. describe META properties of a physical
        # quantity X (weight, flag, count) — the head noun is the meta token
        # (weight/flag/count), not X. Their unit is dimensionless by design.
        if any(
            marker in name
            for marker in (
                "_constraint_weight_of_",
                "_constraint_weight",
                "_exact_flag",
                "_iteration_count",
                "_convergence_count",
            )
        ):
            continue
        # Sensor/instrument qualifier names: ``temperature_sensor_signal_*``
        # describes a signal from a temperature sensor — the word
        # ``temperature`` classifies the sensor type, not the unit.
        # Rise/fall time, amplitude, etc. have time or voltage units.
        if f"{token}_sensor" in name or f"{token}_probe" in name:
            continue
        # ``mass_spectrometer`` is an instrument name — ``mass`` classifies
        # the spectrometer type (mass vs optical), not a mass quantity.
        if token == "mass" and "mass_spectrometer" in name:
            continue
        # ``energy_transport`` is a compound transport concept. The head noun
        # is the transport quantity, and ``energy`` classifies what is being
        # transported. Unit is a transport velocity (m/s) or diffusivity
        # (m^2/s), not energy.
        if token == "energy" and "energy_transport" in name:
            continue

        if dimensionless:
            issues.append(
                f"audit:name_unit_consistency_check: name contains '{token}' "
                f"but unit is dimensionless ('{unit}'); expected one of "
                f"{sorted(expected_units)}"
            )
            continue

        if unit in expected_units:
            continue
        # Accept compound units that list one expected unit as a factor or
        # exponentiated component (e.g. ``m^-3.W`` for power density is
        # already filtered above; ``N.m`` for torque is not a power issue).
        tokens_in_unit = set(re.findall(r"[A-Za-z]+", unit))
        if expected_units & tokens_in_unit:
            continue
        issues.append(
            f"audit:name_unit_consistency_check: name contains '{token}' "
            f"but unit='{unit}' is not in expected set "
            f"{sorted(expected_units)}"
        )

    return issues


def multi_subject_check(candidate: dict[str, Any]) -> list[str]:
    """Detect names combining two different subject segments.

    Uses the flat compatibility projection only to detect a binary expression;
    validity remains the lossless grammar adapter's responsibility.
    """
    issues: list[str] = []
    name = candidate.get("id") or candidate.get("standard_name") or ""
    if not name:
        return issues

    try:
        from imas_standard_names.grammar import parse_standard_name

        # The public parser assigns every token to one semantic role and
        # rejects two primary subjects.  A successful parse therefore proves
        # that subject-looking text in another role (for example a locus
        # owner) is not a second subject.
        parsed = parse_standard_name(name)
        # Binary operator implies two operands — this is legitimate
        if hasattr(parsed, "binary_operator") and parsed.binary_operator is not None:
            return issues
        return issues
    except Exception:
        # Parse failure (incl. ISN ≥rc35 stacking / non-canonical-order
        # rejections) does NOT exempt the name from this audit — the greedy
        # heuristic below is purely lexical. Multi-subject names like
        # ``electron_deuterium_density`` raise at parse and must still be
        # flagged with the specific multi-subject reason.
        pass

    # Heuristic: check if name contains two subject enum values.
    # Use greedy longest-match so compound subjects like
    # ``deuterium_tritium`` consume their constituent tokens and prevent
    # ``deuterium`` + ``tritium`` from being counted as two subjects.
    try:
        from imas_standard_names.grammar import Subject

        # Sort longest-first for greedy matching
        all_subjects = sorted((s.value for s in Subject), key=len, reverse=True)
        remaining = name
        matched_subjects: list[str] = []
        for sv in all_subjects:
            # Match the subject value as a whole-word substring
            # (delimited by underscores or string boundaries)
            pattern = rf"(?:^|_){re.escape(sv)}(?:_|$)"
            if re.search(pattern, remaining):
                matched_subjects.append(sv)
                # Remove matched tokens so shorter subjects sharing the
                # same tokens (e.g. ``deuterium`` inside
                # ``deuterium_tritium``) are not double-counted.
                remaining = re.sub(pattern, "_", remaining).strip("_")

        # Exempt known unit-qualifier compounds where a subject token appears
        # as a modifier rather than a true subject. These are conventional
        # particle-count conversions in the DD, not dual subjects.
        #   - `*_electron_equivalent` — ionization-equivalent particle count
        #     (e.g. hydrogen molecule released → N electrons on full ionization)
        #   - `*_electron_temperature_equivalent` — temperature expressed as kT/e
        if name.endswith("_electron_equivalent"):
            matched_subjects = [s for s in matched_subjects if s != "electron"]

        # Exempt metadata/flag descriptors — names ending in ``_flag``,
        # ``_index``, or containing ``_state_`` reference classification
        # attributes rather than two physical subjects. E.g.
        # ``ion_state_neutral_flag`` describes a flag on the ion-state
        # enum; ``neutral`` is an enum value, not a second subject.
        _META_TOKENS = ("_flag", "_index", "_state_", "_type_flag")
        if any(tok in name for tok in _META_TOKENS):
            matched_subjects = []

        # Exempt compound physical_base patterns where a subject token
        # appears as part of a transport coefficient or diffusivity name.
        # E.g. ``ion_particle_diffusivity`` has subject=ion and
        # physical_base=particle_diffusivity — ``particle`` here is part
        # of the base, not a second subject.
        _COMPOUND_PB_TOKENS = (
            "particle_diffusivity",
            "particle_diffusion_coefficient",
            "particle_flux",
            "particle_source",
            "particle_source_rate",
            "particle_sink",
            "particle_confinement",
            "particle_radial_diffusivity",
            "particle_convection_velocity",
            "particle_convection_coefficient",
        )
        if any(cpb in name for cpb in _COMPOUND_PB_TOKENS):
            matched_subjects = [s for s in matched_subjects if s != "particle"]

        # Exempt orbit-classification and energy-classification subject
        # modifiers that form compound subjects with a following species.
        # E.g. ``trapped_electron`` is ONE compound subject, not two
        # separate subjects ``trapped`` + ``electron``.
        # ``co_passing_ion`` = co-passing ion (single compound subject).
        # ``fast_particles`` = fast particles (single compound subject).
        # ``total_thermal`` = total thermal (aggregator, not two subjects).
        _MODIFIER_SUBJECTS = frozenset(
            {
                "trapped",
                "co_passing",
                "counter_passing",
                "fast",
                "thermal",
                "total",
                "runaway",
            }
        )
        modifier_count = sum(1 for s in matched_subjects if s in _MODIFIER_SUBJECTS)
        if modifier_count > 0:
            if len(matched_subjects) - modifier_count >= 1:
                # Keep only the non-modifier subjects (the species they qualify)
                matched_subjects = [
                    s for s in matched_subjects if s not in _MODIFIER_SUBJECTS
                ]
            else:
                # ALL matched subjects are modifiers (e.g. trapped + fast) —
                # no true species subject present, so no dual-subject conflict
                matched_subjects = []

        # Exempt ``_to_{subject}_particles`` target descriptors in
        # collisional power transfer names. The ``_to_`` connector
        # separates source species from target population — only
        # the source subject counts.
        if "_to_" in name and "particles" in matched_subjects:
            matched_subjects = [s for s in matched_subjects if s != "particles"]

        # Exempt ``state`` in transfer patterns — it describes charge/
        # quantum state of the target species, not a separate subject.
        # E.g. ``…_to_thermal_ion_state`` has state=ion charge state.
        if "_to_" in name and "state" in matched_subjects:
            matched_subjects = [s for s in matched_subjects if s != "state"]

        # Exempt collisional target patterns: ``_with_{subject}``
        # E.g. ``torque_density_due_to_coulomb_collisions_with_ion``
        # has source species (fast_particle) and target species (ion).
        # The ``_with_`` connector marks the collision partner, not a
        # second primary subject.
        with_match = re.search(r"_with_(\w+)$", name)
        if with_match:
            target = with_match.group(1)
            # Remove the collision target from matched subjects
            matched_subjects = [s for s in matched_subjects if s != target]

        # Exempt ratio/comparison/transfer patterns:
        # ``{species1}_to_{species2}_…`` uses ``_to_`` as a conventional
        # connector between source and target species.  This check runs
        # AFTER modifier removal so that compound subjects like
        # ``fast_particle … _to_thermal_ion`` correctly reduce to 2
        # non-modifier subjects (particle, ion) and get exempted.
        if "_to_" in name and len(matched_subjects) == 2:
            matched_subjects = []

        if len(matched_subjects) >= 2:
            issues.append(
                f"audit:multi_subject_check: name contains multiple subjects: "
                f"{matched_subjects}"
            )
    except Exception:
        pass

    return issues


def cocos_specificity_check(
    candidate: dict[str, Any],
    source_cocos_type: str | None = None,
) -> list[str]:
    """If source path has COCOS transformation type, description must mention COCOS.

    Checks that the documentation contains the string ``COCOS`` and a digit
    when the source DD path is tagged with a ``cocos_transformation_type``.
    """
    issues: list[str] = []
    if not source_cocos_type:
        return issues

    doc = candidate.get("documentation") or ""
    desc = candidate.get("description") or ""
    combined = doc + " " + desc

    has_cocos = "COCOS" in combined or "cocos" in combined.lower()
    has_digit = bool(re.search(r"COCOS\s*\d", combined, re.IGNORECASE))

    if not (has_cocos and has_digit):
        issues.append(
            f"audit:cocos_specificity_check: source has cocos_transformation_type="
            f"'{source_cocos_type}' but documentation lacks 'COCOS <digit>'"
        )

    return issues


def generic_noun_check(candidate: dict[str, Any]) -> list[str]:
    """Flag names that are bare generic nouns without physics-specific qualifiers.

    A standard name must be self-describing. Names like ``geometry``, ``data``,
    ``value``, or ``measure`` require source-path context to interpret and
    cannot be used as standalone identifiers across facilities.
    """
    name = str(candidate.get("id") or candidate.get("name") or "").strip()
    if not name:
        return []
    tokens = [t for t in name.split("_") if t]
    if len(tokens) == 0:
        return []

    if len(tokens) == 1 and tokens[0] in _GENERIC_NOUN_NAMES:
        return [
            f"audit:generic_noun_check: name '{name}' is a bare generic noun; "
            "add a physics-specific qualifier (e.g. 'grid_object_geometry' "
            "instead of 'geometry')"
        ]

    if len(tokens) == 2:
        if tokens[-1] in _GENERIC_NOUN_NAMES and tokens[0] in {
            "raw",
            "input",
            "output",
            "generic",
            "basic",
        }:
            return [
                f"audit:generic_noun_check: name '{name}' uses a generic "
                "qualifier + generic noun; specify the physical quantity"
            ]

    return []


def tautology_check(candidate: dict[str, Any]) -> list[str]:
    """Flag tautological preposition chains like 'position_of_X_position'.

    Detects patterns where the same head noun (position, component, coordinate,
    etc.) appears on both sides of an ``_of_`` connector. These names are
    stylistically awkward and signal a missing physics-specific qualifier.
    """
    name = str(candidate.get("id") or candidate.get("name") or "").strip()
    if "_of_" not in name:
        return []

    parts = name.split("_of_")
    if len(parts) < 2:
        return []

    issues: list[str] = []
    for i in range(len(parts) - 1):
        left_tokens = parts[i].split("_")
        right_tokens = parts[i + 1].split("_")
        if not left_tokens or not right_tokens:
            continue
        left_head = left_tokens[-1]
        right_head = right_tokens[-1]
        if left_head in _TAUTOLOGY_HEADS and left_head == right_head:
            issues.append(
                f"audit:tautology_check: name '{name}' repeats head noun "
                f"'{left_head}' across '_of_' (tautological chain); "
                f"replace the second occurrence with a specific qualifier"
            )
            break

    return issues


def spectral_suffix_check(candidate: dict[str, Any]) -> list[str]:
    """Flag names ending in spectral-decomposition suffixes.

    Names like ``*_fourier_coefficients``, ``*_fourier_modes``, or
    ``*_harmonics`` place the decomposition type at the end as a generic
    suffix. The preferred pattern is ``mode_<n>_of_<quantity>`` or to name
    the decomposition component explicitly (e.g. ``fourier_amplitude_of_X``).
    """
    name = str(candidate.get("id") or candidate.get("name") or "").strip().lower()
    bad_suffixes = (
        "_fourier_coefficients",
        "_fourier_coefficient",
        "_fourier_modes",
        "_fourier_mode",
        "_harmonics",
        "_harmonic_coefficients",
    )
    for suf in bad_suffixes:
        if name.endswith(suf):
            return [
                f"audit:spectral_suffix_check: name '{name}' ends with "
                f"spectral suffix '{suf}'; use a mode-prefixed or "
                "amplitude-of-quantity pattern instead"
            ]
    return []


# Abbreviation prefixes/infixes forbidden by NC-5. A standard name must spell
# the concept out in full — no truncation or contraction.
_FORBIDDEN_ABBREVIATIONS = (
    ("norm_", "normalized_"),
    ("_norm_", "_normalized_"),
    ("perp_", "perpendicular_"),
    ("_perp_", "_perpendicular_"),
    ("par_", "parallel_"),
    ("_par_", "_parallel_"),
    ("temp_", "temperature_"),
    ("_temp_", "_temperature_"),
    ("pos_", "position_"),
    ("_pos_", "_position_"),
    ("max_", "maximum_"),
    ("_max_", "_maximum_"),
    ("min_", "minimum_"),
    ("_min_", "_minimum_"),
    ("avg_", "average_"),
    ("_avg_", "_average_"),
    ("sep_", "separatrix_"),
    ("_sep_", "_separatrix_"),
    ("ec_", "electron_cyclotron_"),
    ("_ec_", "_electron_cyclotron_"),
    ("ic_", "ion_cyclotron_"),
    ("_ic_", "_ion_cyclotron_"),
    ("nbi_", "neutral_beam_injector_"),
    ("_nbi_", "_neutral_beam_injector_"),
    ("lh_", "lower_hybrid_"),
    ("_lh_", "_lower_hybrid_"),
)


def abbreviation_check(candidate: dict[str, Any]) -> list[str]:
    """Flag names that use truncated/abbreviated concept words.

    NC-5 mandates spelled-out concept words. Common offenders that slip past
    the LLM despite the prompt rule: ``norm_``, ``perp_``, ``par_``,
    ``temp_``, ``pos_``, ``max_``, ``min_``, ``sep_``. This audit catches
    them deterministically.

    False-positive safety: ``min``, ``max``, and ``avg`` are only flagged at
    token boundaries (prefix, suffix, or between underscores). Chemical
    element symbols and unit tokens are not affected since this audit only
    inspects the standard-name identifier, not units or documentation.
    """
    name = str(candidate.get("id") or candidate.get("name") or "").strip().lower()
    if not name:
        return []
    tokens = set(name.split("_"))
    issues: list[str] = []
    seen_bare: set[str] = set()
    for abbrev, full in _FORBIDDEN_ABBREVIATIONS:
        # Strict token-boundary match: the abbreviation must appear as a
        # whole token in the name, never as a letter subsequence inside
        # another word (e.g. ``ic`` must not match ``ionic``).
        bare = abbrev.strip("_")
        if bare in seen_bare:
            continue
        if bare in tokens:
            issues.append(
                f"audit:abbreviation_check: name '{name}' contains "
                f"abbreviation '{bare}'; spell as '{full.strip('_')}'"
            )
            seen_bare.add(bare)
            break  # one report per name is sufficient
    return issues


# Description tokens that indicate spectral/decomposition semantics. If the
# description claims the quantity is a Fourier coefficient/spectral mode but
# the name carries none of these markers, the name-description pair is
# inconsistent.
_SPECTRAL_DESC_PATTERNS = (
    "fourier coefficient",
    "fourier mode",
    "spectral coefficient",
    "spectral mode",
    "harmonic amplitude",
    "harmonic coefficient",
)
_SPECTRAL_NAME_MARKERS = (
    "mode_",
    "_mode_",
    "_amplitude",
    "fourier",
    "harmonic",
    "spectral",
)


def _has_structured_decomposition(candidate: dict[str, Any], name: str) -> bool:
    """Return whether ISN structure or graph family structure encodes a split.

    Postfix operators are the public grammar representation of a derived view
    of an underlying quantity.  For a structural parent, a live child carrying
    such an operator proves that the parent names the decomposition family.
    The child identities come from graph ``HAS_PARENT`` relationships collected
    by the validation query, rather than inferred from spelling.
    """

    try:
        ir = _parse_audit_ir(name)
    except (TypeError, ValueError):
        return any(marker in name for marker in _SPECTRAL_NAME_MARKERS)

    if any(
        _operator_kind(operator) == "unary_postfix"
        for operator in list(getattr(ir, "operators", ()) or ())
    ):
        return True

    # The public parser's flat-prefix compatibility can project a registered
    # operator into the qualifier list.  Its membership in the authoritative
    # operator registry still proves the identity transforms its base rather
    # than naming only the unmodified quantity.
    if any(
        str(getattr(qualifier, "token", "") or "") in _registered_operator_tokens()
        for qualifier in list(getattr(ir, "qualifiers", ()) or ())
    ):
        return True

    for child_name in candidate.get("children") or ():
        try:
            child_ir = _parse_audit_ir(str(child_name))
        except (TypeError, ValueError):
            continue
        if any(
            _operator_kind(operator) == "unary_postfix"
            for operator in list(getattr(child_ir, "operators", ()) or ())
        ):
            return True
    return False


def _build_uk_to_us_mapping() -> dict[str, str]:
    """Build UK→US spelling map from breame's dictionary.

    Falls back to a minimal hardcoded set if breame is unavailable.
    """
    try:
        from breame.spelling import BRITISH_ENGLISH_SPELLINGS

        return {uk.lower(): us.lower() for uk, us in BRITISH_ENGLISH_SPELLINGS.items()}
    except (ImportError, AttributeError):
        return {
            "normalised": "normalized",
            "polarised": "polarized",
            "ionised": "ionized",
            "centre": "center",
            "fibre": "fiber",
            "metre": "meter",
            "colour": "color",
            "behaviour": "behavior",
            "modelled": "modeled",
            "catalogue": "catalog",
        }


# Words breame's UK→US table maps but that are the standard American spelling
# in scientific/engineering usage, so must NOT be flagged. "gauge" is the
# primary US headword (Merriam-Webster); "gage" is only a niche technical
# variant, and the IMAS DD itself writes "gauge" (pressure gauge, strain
# gauge). Keep the left-hand (mapped) form off the flag list.
_SPELLING_ALLOWLIST = frozenset({"gauge", "gauged", "gauges"})

_UK_TO_US_SPELLING = {
    uk: us
    for uk, us in _build_uk_to_us_mapping().items()
    if uk not in _SPELLING_ALLOWLIST
}

_UK_WORD_RE = re.compile(
    r"\b(" + "|".join(re.escape(w) for w in _UK_TO_US_SPELLING) + r")\b",
    re.IGNORECASE,
)


def american_spelling_check(candidate: dict[str, Any]) -> list[str]:
    """Flag British spellings in the name or any prose field.

    The ISN catalog uses American spelling throughout (``normalized`` not
    ``normalised``, ``polarized`` not ``polarised``). Names or
    descriptions containing British variants violate NC-17 and are
    quarantined so they can be regenerated with the canonical spelling.
    """
    issues: list[str] = []
    name = str(candidate.get("id") or candidate.get("name") or "").strip()
    fields: list[tuple[str, str]] = []
    if name:
        fields.append(("name", name.replace("_", " ")))
    for fld in ("description", "documentation", "validity_domain"):
        val = candidate.get(fld)
        if isinstance(val, str) and val.strip():
            fields.append((fld, val))
    constraints = candidate.get("constraints")
    if isinstance(constraints, list):
        for i, c in enumerate(constraints):
            if isinstance(c, str) and c.strip():
                fields.append((f"constraints[{i}]", c))

    seen: set[tuple[str, str]] = set()
    for field_name, text in fields:
        for m in _UK_WORD_RE.finditer(text):
            uk = m.group(0).lower()
            us = _UK_TO_US_SPELLING[uk]
            key = (field_name, uk)
            if key in seen:
                continue
            seen.add(key)
            issues.append(
                f"audit:american_spelling_check: field '{field_name}' "
                f"contains British spelling '{m.group(0)}'; use '{us}' "
                f"(ISN catalog follows American convention — NC-17)"
            )
    return issues


def logarithmic_unit_prefix_check(candidate: dict[str, Any]) -> list[str]:
    """Reject applying a logarithm operator to an already logarithmic unit.

    A logarithmic unit encodes a logarithm of a reference ratio in its value.
    Applying a logarithm unary prefix to that value therefore composes a second
    logarithm rather than naming the measured quantity represented by the unit.
    """
    name = str(candidate.get("id") or candidate.get("name") or "").strip()
    unit = str(candidate.get("unit") or "").strip()
    if not name or not unit:
        return []

    from iter_codex.units.dd_unit_exceptions import canonical_or_none

    canonical_unit = canonical_or_none(unit)
    if canonical_unit not in _logarithmic_unit_symbols():
        return []

    try:
        operators = list(getattr(_parse_audit_ir(name), "operators", ()) or ())
    except (TypeError, ValueError):
        return []
    logarithm_prefixes = _isn_logarithm_prefix_tokens()
    for operator in operators:
        if _operator_kind(operator) != "unary_prefix":
            continue
        if str(getattr(operator, "op", "") or "") not in logarithm_prefixes:
            continue
        return [
            "audit:logarithmic_unit_prefix_check: "
            f"name '{name}' applies a logarithm unary prefix to logarithmic "
            f"unit '{canonical_unit}'; the unit already encodes a logarithm "
            "of its reference ratio"
        ]
    return []


def name_description_consistency_check(candidate: dict[str, Any]) -> list[str]:
    """Flag names whose description asserts a different concept than the name.

    Specifically detects the case where the description describes a
    Fourier/spectral decomposition but the name is simply the underlying
    quantity (e.g. ``normal_magnetic_field`` described as
    "Fourier coefficients of the normal component ..."). Either the name
    must mark the decomposition explicitly, or the description must be
    rewritten to describe the underlying quantity.
    """
    name = str(candidate.get("id") or candidate.get("name") or "").strip().lower()
    description = str(candidate.get("description") or "").lower()
    if not name or not description:
        return []
    # Only flag when description strongly implies a decomposition
    if not any(pat in description for pat in _SPECTRAL_DESC_PATTERNS):
        return []
    # The name or its authoritative structural family carries a decomposition.
    if _has_structured_decomposition(candidate, name):
        return []
    return [
        f"audit:name_description_consistency_check: description of '{name}' "
        "claims a spectral/Fourier decomposition but the name encodes only "
        "the underlying quantity; either add a decomposition marker to the "
        "name or rewrite the description"
    ]


_REPRESENTATION_NAME_RE = re.compile(
    r"(?:"
    # Generic coefficient / basis / spline / ggd / fourier suffixes
    r"_(?:coefficients|ggd|basis|spline|fourier_modes|harmonics_coefficients)"
    # GGD-coefficient variants
    r"|_ggd_coefficients"
    r"|_coefficient_on_ggd"
    # Interpolation coefficient variants (singular/plural, optional _on_ggd)
    r"|_interpolation_coefficients?(?:_on_ggd)?"
    # Finite-element coefficient variants (base + real/imaginary split)
    r"|_finite_element(?:_interpolation)?_coefficients?"
    r"|_finite_element_coefficients_(?:real|imaginary)_part"
    r")"
    r"(?:_|$)"
)

#: Heuristic regex: bare ``_on_ggd$`` suffix — flagged only when the
#: DD source path carries a GGD marker (``/ggd/`` or ``/grids_ggd/``).
#: Avoids false positives on legitimate ``_on_<other>`` suffixes.
_ON_GGD_SUFFIX_RE = re.compile(r"_on_ggd$")


def representation_artifact_check(
    candidate: dict[str, Any], source_path: str | None = None
) -> list[str]:
    """Flag names whose final tokens describe a basis-function representation.

    Names ending in ``_coefficients``, ``_ggd_coefficients``,
    ``_coefficient_on_ggd``, ``_interpolation_coefficient(s)(_on_ggd)``,
    ``_finite_element_coefficients_(real|imaginary)_part``, ``_basis``,
    ``_spline``, ``_fourier_modes`` etc. are storage representations of an
    underlying physical field, not standalone physics concepts.  They should
    be quarantined and the corresponding source path skipped at classification.

    A bare ``_on_ggd$`` suffix is flagged only when *source_path* carries a
    GGD marker (``/ggd/`` or ``/grids_ggd/``) — this avoids false positives
    on legitimate ``_on_<other>`` compound terms.
    """
    name = str(candidate.get("id") or candidate.get("name") or "").strip().lower()
    if not name:
        return []
    if _REPRESENTATION_NAME_RE.search(name):
        return [
            f"audit:representation_artifact_check: name '{name}' encodes a "
            "basis-function or grid representation; the underlying physical "
            "quantity already has a standard name on the sibling path — "
            "this path should have been classified as skip"
        ]
    # Heuristic _on_ggd$ — only fire when DD source path carries a GGD marker
    if (
        _ON_GGD_SUFFIX_RE.search(name)
        and source_path
        and ("/ggd/" in source_path or "/grids_ggd/" in source_path)
    ):
        return [
            f"audit:representation_artifact_check: name '{name}' ends in "
            "'_on_ggd' and its DD source path contains a GGD marker — this "
            "is a grid-representation storage node, not a physics concept; "
            "the source path should have been classified as skip"
        ]
    return []


# Verbs/processes that are mis-used with the ``due_to_<X>`` template.  These
# fall into two classes:
#  - ``during_X`` would be more accurate (the X is a temporal event, not a
#    physical cause): disruption, breakdown, ramp_up, ramp_down, flat_top
#  - ``due_to_X_<verb>`` is required (X is an adjective, not a process noun):
#    ohmic → ohmic_dissipation/ohmic_heating
_DURE_TO_TEMPORAL = {
    "disruption",
    "breakdown",
    "ramp_up",
    "ramp_down",
    "flat_top",
    "shutdown",
    "startup",
}
_DURE_TO_ADJECTIVE = {
    "ohmic": "ohmic_dissipation or ohmic_heating",
    "neutral_beam": "neutral_beam_injection",
    "wave": "wave_heating",
    "halo": "halo_currents",
    "runaway": "runaway_electrons",
    "fast_ion": "fast_ions",
    "alpha": "alpha_particle_heating",
    "resistive": "resistive_dissipation or resistive_diffusion",
    "non_inductive": "non_inductive_drive or non_inductive_current_drive",
    "inductive": "inductive_drive",
    "turbulent": "turbulent_transport",
    "neoclassical": "neoclassical_transport",
    "anomalous": "anomalous_transport",
    "thermal": "thermal_fusion",
}


def causal_due_to_check(candidate: dict[str, Any]) -> list[str]:
    """Flag misuse of the ``due_to_<process>`` grammatical template.

    The ``due_to_`` template asserts a causal physical process.  It is wrong
    when the trailing token is a temporal event (use ``during_<event>``) or
    a bare adjective (use ``due_to_<adjective>_<process_noun>``).
    """
    name = str(candidate.get("id") or candidate.get("name") or "").strip().lower()
    if "_due_to_" not in name:
        return []
    issues: list[str] = []
    suffix = name.split("_due_to_", 1)[1]

    isn_processes = _isn_process_tokens()
    # Exempt any ISN-registered process token — these are canonically valid
    # targets of the ``due_to_`` template regardless of English part-of-speech.
    if suffix in isn_processes or suffix.split("_", 1)[0] in isn_processes:
        return []

    for event in _DURE_TO_TEMPORAL:
        if event in isn_processes:
            continue
        if suffix == event or suffix.startswith(event + "_"):
            issues.append(
                f"audit:causal_due_to_check: name '{name}' uses 'due_to_{event}' — "
                f"'{event}' is a temporal event, not a physical process; use "
                f"'during_{event}' instead"
            )
            break
    for adj, suggestion in _DURE_TO_ADJECTIVE.items():
        if adj in isn_processes:
            continue
        if suffix == adj or suffix == adj + "_":
            issues.append(
                f"audit:causal_due_to_check: name '{name}' uses 'due_to_{adj}' — "
                f"'{adj}' is an adjective, not a process noun; "
                f"suggested_fix=due_to_{suggestion}"
            )
            break
    return issues


FIELD_DEVICE_WHITELIST = {
    "vacuum_toroidal_field_function",
    "vacuum_toroidal_field_flux_function",
    "resistance_of_poloidal_field_coil",
}

_FIELD_QUALIFIERS = (
    "magnetic",
    "electric",
    "radiation",
    "displacement",
    "velocity",
    "temperature",
    "pressure",
    "density",
    "flow",
    "vector",
)


def implicit_field_check(candidate: dict[str, Any]) -> list[str]:
    """Flag bare ``_field`` token without a qualifier (e.g. ``vacuum_toroidal_field``).

    The IMAS catalog and ISN convention require explicit ``magnetic_field``,
    ``electric_field``, etc. — never the colloquial bare ``field``.
    """
    name = candidate.get("id", "")
    if not name:
        return []
    # Device whitelist: names referring to physical devices (field coils,
    # toroidal-field machines) use "field" as a device qualifier, not a
    # physics-field concept.
    if name in FIELD_DEVICE_WHITELIST or "_field_coil" in name:
        return []
    # Constraint selectors (use_exact_*) reference the field they constrain
    # and legitimately use bare "_field" in the constraint target name.
    # Most are filtered by the extract-deny gate, but any that
    # survive should not be penalised for the constraint target's phrasing.
    if name.startswith("use_exact_"):
        return []
    # ``field_of_view`` is an optics term (viewing cone), not a physics
    # field.  Skip names containing this compound.
    if "field_of_view" in name:
        return []
    working_name = name
    try:
        working_name = _without_compounds(
            name, _nonbase_field_compounds(_parse_audit_ir(name))
        )
    except (TypeError, ValueError):
        # Invalid names retain the conservative lexical check. Parse failure
        # must not become an audit bypass.
        pass
    tokens = working_name.split("_")
    issues: list[str] = []
    for i, tok in enumerate(tokens):
        if tok != "field":
            continue
        prev = tokens[i - 1] if i > 0 else ""
        if prev not in _FIELD_QUALIFIERS:
            issues.append(
                f"audit:implicit_field_check: name '{name}' contains bare '_field' "
                f"after '{prev or '<start>'}'; qualify as 'magnetic_field', "
                f"'electric_field', etc."
            )
            break
    return issues


def density_unit_consistency_check(candidate: dict[str, Any]) -> list[str]:
    """Flag ``_density`` suffix when the declared unit lacks an inverse-length factor.

    A "density" in physics is a quantity per unit volume / area / length. The
    declared unit must therefore include ``m^-3`` (volumetric), ``m^-2``
    (areal), or ``m^-1`` (linear). Names ending in ``_density`` whose unit is
    a bare extensive quantity (e.g. ``kg.m.s^-1`` for momentum) are misnamed —
    drop ``_density`` or rename to reflect the actual quantity.

    Examples flagged:
    - ``toroidal_angular_momentum_density`` with unit ``kg.m.s^-1`` (linear
      momentum, not density).
    - ``electron_pressure_density`` with unit ``Pa`` (pressure already has
      energy-per-volume dimensions; ``_density`` is redundant).
    """
    name = candidate.get("id", "")
    unit = (candidate.get("unit") or "").strip()
    if not name or not unit:
        return []
    if "_density" not in name and not name.endswith("_density"):
        return []
    # Skip constraint-metadata suffixes: names like
    # ``toroidal_current_density_constraint_measurement_time`` carry
    # ``_density`` in the base quantity, not in the metadata suffix.
    # The unit refers to the suffix semantics (e.g. ``s`` for time).
    _CONSTRAINT_SUFFIXES = (
        "_constraint_measurement_time",
        "_constraint_weight",
        "_constraint_reconstructed",
        "_constraint_measured",
        "_constraint_time_measurement",
        "_constraint_position",
        "_constraint",
    )
    for suffix in _CONSTRAINT_SUFFIXES:
        if name.endswith(suffix):
            return []
    # Meta-prefix patterns: ``measurement_time_of_X_density_constraint``,
    # ``time_of_X_density_*`` describe a meta property of the constraint,
    # not the density itself. Unit refers to the meta property (s, weight).
    _META_PREFIXES = (
        "measurement_time_of_",
        "time_of_",
        "position_of_",
        "weight_of_",
        "exact_flag_of_",
    )
    for prefix in _META_PREFIXES:
        if name.startswith(prefix):
            return []
    # Acceptable density unit factors: any negative power of m.
    if "m^-" in unit or "m**-" in unit:
        return []
    # Special case: dimensionless density (rare but valid for fractions/probabilities)
    # is not flagged — declared unit "1" is allowed.
    if unit in {"1", ""}:
        return []
    # Spectral density: "density" in spectral context means per-frequency or
    # per-wavenumber, not per-volume. The unit refers to the extensive quantity.
    if "_spectrum" in name or "_spectral" in name:
        return []
    return [
        f"audit:density_unit_consistency_check: name '{name}' ends with "
        f"'_density' but declared unit '{unit}' has no inverse-length factor "
        f"(expected m^-1, m^-2, or m^-3). Either drop '_density' or correct "
        f"the unit."
    ]


def vector_field_component_check(candidate: dict[str, Any]) -> list[str]:
    """Flag ``_coordinate_of_<vector_field>`` and recommend short-form ``<axis>_<vector_field>``.

    The cylindrical-coordinate vocabulary (``radial``, ``vertical``, ``toroidal``,
    ``major_radius``, ``z_coordinate``) describes a *point in space*. When the
    target ``X`` is itself a vector field (surface normal, magnetic field vector,
    velocity vector), the correct usage is ``<axis>_<X>`` — you
    project the vector onto an axis, you do not extract a coordinate.

    Caught from equilibrium iteration:
    ``vertical_coordinate_of_surface_normal`` should be
    ``vertical_surface_normal``.
    """
    name = candidate.get("id", "")
    if not name:
        return []
    vector_field_tails = (
        "surface_normal",
        "magnetic_field_vector",
        "electric_field_vector",
        "velocity_vector",
        "current_density_vector",
        "poynting_vector",
    )
    issues: list[str] = []
    for axis in ("radial", "vertical", "toroidal"):
        bad = f"{axis}_coordinate_of_"
        if bad not in name:
            continue
        for tail in vector_field_tails:
            if name.endswith(bad + tail) or (bad + tail + "_") in name:
                issues.append(
                    f"audit:vector_field_component_check: name '{name}' applies "
                    f"'_coordinate_of_' to vector field '{tail}'; rename to "
                    f"'{axis}_{tail}' (vectors have components, "
                    f"points have coordinates)."
                )
    return issues


def position_coordinate_check(candidate: dict[str, Any]) -> list[str]:
    """Flag colloquial ``_position_of_X`` and recommend canonical coordinate vocabulary.

    Names like ``vertical_position_of_antenna``, ``radial_position_of_X`` and
    ``toroidal_position_of_X`` should use the canonical coordinate vocabulary
    that aligns with cylindrical (R, φ, Z) tokamak conventions:

    - ``radial_position_of_X`` → ``major_radius_of_X``.
    - ``toroidal_position_of_X`` → ``toroidal_angle_of_X``.
    - ``vertical_position_of_X`` → ``vertical_coordinate_of_X`` or
      ``z_coordinate_of_X``.

    The check fires unconditionally on the colloquial name pattern (it does not
    require a confirming description) because the canonical vocabulary already
    covers every R/Z/φ-coordinate use case in IMAS. Without this check,
    both forms would leak into the catalog as unintended synonyms.
    """
    name = candidate.get("id", "")
    if not name:
        return []
    issues: list[str] = []
    patterns = (
        ("radial_position_of_", "major_radius_of_<X>"),
        ("toroidal_position_of_", "toroidal_angle_of_<X>"),
        (
            "vertical_position_of_",
            "vertical_coordinate_of_<X> or z_coordinate_of_<X>",
        ),
    )
    for prefix, suggested in patterns:
        if prefix in name:
            issues.append(
                f"audit:position_coordinate_check: name '{name}' uses "
                f"colloquial '{prefix.rstrip('_')}_' form; rename to "
                f"{suggested} (cylindrical-coordinate canonical vocabulary)."
            )
    return issues


def segment_order_check(candidate: dict[str, Any]) -> list[str]:
    """Flag Component tokens appearing as a trailing suffix instead of a prefix.

    ISN grammar places Component segments (``toroidal``, ``poloidal``, ``radial``,
    ``parallel``, ``perpendicular``, ``vertical``, ``diamagnetic``) either as a
    leading prefix or via the ``<axis>_<quantity>`` short form. A
    trailing ``_<component>`` suffix after the quantity reverses segment order.

    Caught from transport iteration:
    ``ion_rotation_frequency_toroidal`` → ``toroidal_ion_rotation_frequency``.
    """
    name = str(candidate.get("id") or candidate.get("name") or "").strip().lower()
    if not name:
        return []
    component_suffixes = (
        "toroidal",
        "poloidal",
        "radial",
        "parallel",
        "perpendicular",
        "vertical",
        "diamagnetic",
    )
    issues: list[str] = []
    for comp in component_suffixes:
        if not name.endswith(f"_{comp}"):
            continue
        stem = name[: -(len(comp) + 1)]
        # Only flag when the stem is a substantive quantity (has at least two
        # tokens AND contains no other component token as a prefix already).
        stem_tokens = stem.split("_")
        if len(stem_tokens) < 2:
            continue
        if stem_tokens[0] in component_suffixes:
            continue
        issues.append(
            f"audit:segment_order_check: name '{name}' ends with component "
            f"token '_{comp}'; Component segments must precede the Subject or "
            f"use '<axis>_<quantity>' short form. Rename to "
            f"'{comp}_{stem}'."
        )
    return issues


_AGGREGATOR_SUFFIXES = (
    "volume_averaged",
    "flux_surface_averaged",
    "surface_averaged",
    "line_averaged",
    "density_averaged",
    "time_averaged",
)


def aggregator_order_check(candidate: dict[str, Any]) -> list[str]:
    """Flag Aggregator tokens appearing as a trailing suffix instead of a prefix.

    ISN grammar places Aggregator segments (``volume_averaged``,
    ``flux_surface_averaged``, ``line_averaged``, ``time_averaged``, etc.) as a
    prefix before the physical base, not as a trailing suffix after it.

    Caught from transport iteration:
    ``ion_temperature_volume_averaged`` → ``volume_averaged_ion_temperature``
    (matches pattern already used by ``volume_averaged_electron_temperature``).
    """
    name = str(candidate.get("id") or candidate.get("name") or "").strip().lower()
    if not name:
        return []
    issues: list[str] = []
    for agg in _AGGREGATOR_SUFFIXES:
        suffix = f"_{agg}"
        if not name.endswith(suffix):
            continue
        stem = name[: -len(suffix)]
        # Skip if the aggregator is immediately after another aggregator prefix
        # (defensive — unlikely in practice).
        if not stem:
            continue
        issues.append(
            f"audit:aggregator_order_check: name '{name}' ends with aggregator "
            f"token '_{agg}'; Aggregator segments must precede the Subject/Base. "
            f"Rename to '{agg}_{stem}'."
        )
    return issues


_DIAMAGNETIC_COMPONENT_PATTERN = "diamagnetic_component_of_"


def diamagnetic_component_check(candidate: dict[str, Any]) -> list[str]:
    """Flag ``diamagnetic_component_of_*`` and ``diamagnetic_<X>`` used as projection — diamagnetic is a drift, not a component.

    ``diamagnetic`` labels a specific drift velocity ``v_dia = B × ∇p / (qnB²)``,
    not a spatial projection axis like ``toroidal`` or ``poloidal``. Using
    ``diamagnetic_component_of_<X>`` or ``diamagnetic_<X>`` as a projection therefore either:

    - Makes no physical sense for scalars and projected fields (e.g.
      ``diamagnetic_electric_field``), or
    - Is redundant for a drift velocity (``v_dia`` IS the diamagnetic drift,
      not a component of something else).

    Canonical constructions:
    - For the drift velocity itself → ``diamagnetic_drift_velocity`` (no
      projection).
    - For a flux driven by the diamagnetic drift → ``diamagnetic_<base>`` or
      ``<base>_due_to_diamagnetic_drift``.
    """
    name = str(candidate.get("id") or candidate.get("name") or "").strip().lower()
    if _DIAMAGNETIC_COMPONENT_PATTERN not in name:
        return []
    tail = name.split(_DIAMAGNETIC_COMPONENT_PATTERN, 1)[1]
    return [
        f"audit:diamagnetic_component_check: name '{name}' uses "
        f"'diamagnetic_component_of_{tail}' — 'diamagnetic' labels a drift "
        f"(v_dia = B × ∇p / (qnB²)), not a spatial projection axis. Use "
        f"'diamagnetic_drift_velocity' for the drift itself, or "
        f"'<base>_due_to_diamagnetic_drift' for a flux driven by it."
    ]


def amplitude_of_prefix_check(candidate: dict[str, Any]) -> list[str]:
    """Flag ``amplitude_of_<X>`` / ``phase_of_<X>`` / ``magnitude_of_<X>`` prefix forms.

    For the amplitude, phase, and magnitude of a quantity ``<X>``, the
    canonical ISN form is the noun-suffix construction ``<X>_amplitude``,
    ``<X>_phase``, ``<X>_magnitude``. The prefix form ``amplitude_of_<X>``
    and siblings break the grammar when ``<X>`` contains a ``_of_`` or
    ``component_of_`` chain (e.g. ``amplitude_of_parallel_*``
    fails the vocabulary consistency check because ``amplitude_of_parallel``
    is not a Component token). Use the noun-suffix form consistently.

    ``real_part_of_`` and ``imaginary_part_of_`` are NOT flagged here —
    ISN grammar parses them correctly as ``transformation=real_part`` /
    ``transformation=imaginary_part`` prefix operators, producing proper
    HAS_PARENT derivation edges to the parent complex quantity.
    """
    name = str(candidate.get("id") or candidate.get("name") or "").strip().lower()
    prefixes = (
        "amplitude_of_",
        "phase_of_",
        "magnitude_of_",
        "modulus_of_",
    )
    for prefix in prefixes:
        if name.startswith(prefix):
            noun = prefix[:-4]  # strip trailing "_of_"
            tail = name[len(prefix) :]
            return [
                f"audit:amplitude_of_prefix_check: name '{name}' uses "
                f"'{prefix}<X>' prefix — canonical ISN form is the "
                f"noun-suffix '{tail}_{noun}'. Prefix forms break grammar "
                f"when <X> contains '_of_' chains."
            ]
    return []


def mode_number_suffix_check(candidate: dict[str, Any]) -> list[str]:
    """Flag ``_per_<axis>_mode_number`` — canonical suffix drops ``_number``.

    The spectral qualifier is ``_per_toroidal_mode`` or ``_per_poloidal_mode``;
    the ``_number`` token is redundant because the mode index is implicit.
    Within a batch the spelling must be consistent: never emit both
    ``_per_toroidal_mode`` and ``_per_toroidal_mode_number``.
    """
    name = str(candidate.get("id") or candidate.get("name") or "").strip().lower()
    bad_suffixes = (
        "_per_toroidal_mode_number",
        "_per_poloidal_mode_number",
    )
    for suffix in bad_suffixes:
        if name.endswith(suffix):
            canonical = suffix.rsplit("_number", 1)[0]
            return [
                f"audit:mode_number_suffix_check: name '{name}' ends with "
                f"'{suffix}' — canonical suffix is '{canonical}' (drop "
                f"'_number'; the mode index is implicit)."
            ]
    return []


def cumulative_prefix_check(candidate: dict[str, Any]) -> list[str]:
    """Flag spatial-integration misnomers like ``cumulative_``/``integrated_``/``running_``.

    DD leaf names ending in ``_inside`` (e.g. ``power_inside_thermal_n_tor``,
    ``current_tor_inside``) denote a quantity integrated inside the enclosing
    flux surface. The canonical ISN suffix is ``_inside_flux_surface`` placed
    directly after the quantity; ``cumulative_`` / ``integrated_`` / ``running_``
    lose the geometric meaning and are not part of the ISN grammar vocabulary.

    NOTE: ``accumulated_`` is NOT flagged here — DD gas-injection and coil-charge
    paths use ``accumulated_`` to denote a running total over time, which is a
    distinct physical concept from spatial flux-surface integration. Time
    accumulation is handled via the ISN process / transformation vocabulary.
    """
    name = str(candidate.get("id") or candidate.get("name") or "").strip().lower()
    # Meta-descriptor prefixes refer to a property OF a named quantity, not to a
    # cumulative/integrated quantity itself. The "integrated_" inside is part of
    # the inner quantity's name (e.g. "line_integrated_electron_density"), so this
    # audit must not fire.
    _META_PREFIXES = (
        "measurement_time_of_",
        "time_of_",
        "position_of_",
        "weight_of_",
        "exact_flag_of_",
    )
    # Also skip meta-flag suffixes that wrap a quantity name (e.g. *_exact_flag,
    # *_iteration_count, *_convergence_count, *_constraint_weight*).
    _META_SUFFIXES = (
        "_exact_flag",
        "_iteration_count",
        "_convergence_count",
        "_constraint_weight",
    )
    if any(name.startswith(p) for p in _META_PREFIXES):
        return []
    if any(s in name for s in _META_SUFFIXES):
        return []
    bad_tokens = ("cumulative_", "integrated_", "running_")
    for bad in bad_tokens:
        stem = bad.rstrip("_")
        working_name = _without_compounds(name, _registered_compounds_containing(stem))
        tokens = working_name.split("_")
        if stem in tokens:
            return [
                f"audit:cumulative_prefix_check: name '{name}' contains "
                f"'{stem}_' — for DD `_inside`-style quantities use the "
                f"suffix `_inside_flux_surface` placed after the quantity "
                f"instead of prefixing with `{stem}_`."
            ]
    return []


# ---- Regex for ad-hoc ratio patterns (C.7) --------------------------------
_ADHOC_RATIO_RE = re.compile(r"^(.+?)_to_(.+?)_ratio$")


def pulse_schedule_reference_check(
    candidate: dict[str, Any],
    source_path: str | None = None,
) -> list[str]:
    """Flag reference/reference-waveform sentinels from pulse_schedule IDS.

    Controller reference targets live under ``pulse_schedule/.../reference``
    or ``pulse_schedule/.../reference_waveform`` and are not physics standard
    name candidates.  Severity: critical.

    Triggers only when the NAME itself encodes a controller reference target —
    i.e. ends with ``_reference`` or ``_reference_waveform``.  A source_path
    under ``pulse_schedule/.../reference`` alone is NOT sufficient, because a
    physics standard name like ``plasma_current`` may legitimately have a
    pulse_schedule controller-reference source attached (the setpoint refers
    to the same physical quantity).  Only the name-suffix variant indicates
    that the SN itself is a control-layer sentinel rather than a physics
    quantity.  Severity: critical.
    """
    name = str(candidate.get("id") or candidate.get("name") or "").strip().lower()
    issues: list[str] = []

    if name.endswith("_reference") or name.endswith("_reference_waveform"):
        issues.append(
            f"audit:pulse_schedule_reference_check: name '{name}' ends with "
            f"a reference/reference_waveform suffix — likely a controller "
            f"reference target, not a physics SN candidate; severity=critical"
        )

    return issues


def ratio_binary_operator_check(candidate: dict[str, Any]) -> list[str]:
    """Flag ad-hoc ratio naming patterns; enforce ``ratio_of_<A>_to_<B>`` form.

    The ISN canonical form for ratios is ``ratio_of_<A>_to_<B>`` (ISN-10).
    Ad-hoc patterns like ``<A>_to_<B>_density_ratio`` or ``<A>_to_<B>_ratio``
    are rejected with a suggested rewrite.
    """
    name = str(candidate.get("id") or candidate.get("name") or "").strip().lower()

    # Accept canonical form
    if name.startswith("ratio_of_") and "_to_" in name:
        return []

    # Detect ad-hoc ``<A>_to_<B>_ratio`` or ``<A>_to_<B>_<noun>_ratio``
    match = _ADHOC_RATIO_RE.match(name)
    if match:
        a_part = match.group(1)
        b_part = match.group(2)
        suggested = f"ratio_of_{a_part}_to_{b_part}"
        return [
            f"audit:ratio_binary_operator_check: name '{name}' uses ad-hoc "
            f"ratio form; canonical ISN form is 'ratio_of_<A>_to_<B>'; "
            f"suggested_fix={suggested}"
        ]

    return []


def instrument_owned_observable_check(candidate: dict[str, Any]) -> list[str]:
    """Flag ``<observable>_of_<instrument>`` anti-pattern (NC-30).

    Radiance, emissivity, temperature, brightness, and similar physical
    observables are properties of the emitting plasma or observed surface,
    NOT of the diagnostic detector that records them. A
    ``radiance_of_visible_camera`` is physically meaningless — the camera has
    responsivity, gain, and filters, but radiance belongs to the emitting
    column. Allow instrument-property nouns (responsivity, throughput,
    sensitivity, filter_bandwidth, field_of_view, integration_time, gain) but
    reject physical observables coupled to instrument tokens.
    """
    name = str(candidate.get("id") or candidate.get("name") or "").strip().lower()

    _INSTRUMENTS = {
        "infrared_camera",
        "visible_camera",
        "xray_camera",
        "hard_xray_camera",
        "soft_xray_camera",
        "camera",
        "spectrometer",
        "bolometer",
        "interferometer",
        "reflectometer",
        "polarimeter",
        "thomson_scattering",
        "langmuir_probe",
        "mirnov_coil",
        "rogowski_coil",
        "flux_loop",
        "bpol_probe",
        "ece_receiver",
        "neutron_detector",
        "mse_diagnostic",
        "cxrs_diagnostic",
        "beam_emission",
    }
    _OBSERVABLES = {
        "radiance",
        "emissivity",
        "brightness",
        "temperature",
        "density",
        "pressure",
        "intensity",
        "spectral_intensity",
        "photon_flux",
        "irradiance",
        "luminance",
        "velocity",
    }
    for obs in _OBSERVABLES:
        for instr in _INSTRUMENTS:
            needle = f"{obs}_of_{instr}"
            if needle in name:
                return [
                    f"audit:instrument_owned_observable_check: name '{name}' "
                    f"attaches physical observable '{obs}' to instrument "
                    f"'{instr}'. Observables belong to the emitting source, "
                    f"not to the detector. Use "
                    f"'{obs}_observed_by_{instr}' or "
                    f"'<source>_{obs}_along_{instr}_line_of_sight'."
                ]
    return []


def profile_suffix_check(candidate: dict[str, Any]) -> list[str]:
    """Flag redundant ``_profile`` suffix on scalar quantities (NC-31).

    Every standard name denotes the scalar value at one coordinate; a
    "profile" is just the same quantity sampled on an axis. The suffix is
    redundant and should be stripped. Genuine profile-shape descriptors
    (peakedness, half_width, aspect_ratio) are permitted.
    """
    name = str(candidate.get("id") or candidate.get("name") or "").strip().lower()
    if not name.endswith("_profile"):
        return []
    # Exempt shape descriptors (where _profile modifies a shape noun)
    _SHAPE_PREFIXES_OK = (
        "peakedness_profile",
        "half_width_profile",
        "aspect_ratio_profile",
    )
    if any(name.endswith(tail) for tail in _SHAPE_PREFIXES_OK):
        return []
    suggested = name[: -len("_profile")]
    return [
        f"audit:profile_suffix_check: name '{name}' ends with redundant "
        f"'_profile' suffix. All spatial standard names are profiles by "
        f"convention — strip the suffix. suggested_fix={suggested}"
    ]


# Compound-subject pairs that look like token repetition but are legitimate
# fusion reactions or species identifiers.
_COMPOUND_SUBJECT_PAIRS = frozenset(
    {
        "deuterium_deuterium",
        "deuterium_tritium",
        "tritium_tritium",
        # Legitimate adjacent-duplicate compounds in fusion plasma physics
        "beam_beam",  # beam-beam reactions (NBI × NBI fusion)
    }
)

# Grammar connectives — these are structural glue, not content tokens,
# and must never trigger the repeated-token audit.
_GRAMMAR_CONNECTIVES = frozenset(
    {"of", "at", "per", "due", "to", "in", "by", "for", "along", "from"}
)


def adjacent_duplicate_token_check(candidate: dict[str, Any]) -> list[str]:
    """Flag names where a token appears immediately adjacent to itself.

    Catches LLM composition bugs like ``toroidal_magnetic_magnetic_field_probe``
    or ``poloidal_magnetic_magnetic_field_probe_constraint_weight`` where the
    composer concatenates a subject and physical_base that share the same
    terminal/leading token, producing a tautological doubled word.

    This is narrower than :func:`repeated_token_check` — it only flags
    immediately-adjacent duplicates (``magnetic_magnetic``), never
    non-adjacent repetitions (``magnetic_field_at_magnetic_axis``).

    Legitimate adjacent compounds (``deuterium_deuterium``, ``beam_beam``)
    are collapsed via :data:`_COMPOUND_SUBJECT_PAIRS` before the scan.

    Severity: critical — quarantines the candidate.
    """
    name = str(candidate.get("id") or candidate.get("name") or "").strip().lower()
    if not name:
        return []

    working = name
    for pair in _COMPOUND_SUBJECT_PAIRS:
        working = working.replace(pair, f"_compound_{pair.replace('_', '')}_")

    tokens = working.split("_")
    for i in range(1, len(tokens)):
        a, b = tokens[i - 1], tokens[i]
        if not a or not b:
            continue
        if a == b and a not in _GRAMMAR_CONNECTIVES and not a.startswith("compound"):
            return [
                f"audit:adjacent_duplicate_token_check: name '{name}' contains "
                f"adjacent duplicate token '{a}_{b}' — likely LLM concatenation "
                f"bug (e.g. subject ending in '{a}' + base starting with '{a}')"
            ]
    return []


def repeated_token_check(candidate: dict[str, Any]) -> list[str]:
    """Flag names where a content token appears more than once.

    Splits the name on ``_`` and checks for duplicated tokens after
    filtering out grammar connectives (``of``, ``at``, ``per``, …).
    Compound-subject tokens like ``deuterium_deuterium`` are treated
    as atomic units and collapsed before the duplicate scan.
    """
    name = str(candidate.get("id") or candidate.get("name") or "").strip().lower()
    if not name:
        return []

    def _repeated_token(
        working_name: str, protected_compounds: tuple[str, ...] = ()
    ) -> str | None:
        """Return the first duplicate in one lexical expression scope."""
        working = _without_compounds(working_name, protected_compounds)
        for pair in _COMPOUND_SUBJECT_PAIRS:
            working = working.replace(pair, f"_compound_{pair.replace('_', '')}_")

        tokens = [
            token
            for token in working.split("_")
            if token
            and token not in _GRAMMAR_CONNECTIVES
            and not token.startswith("compound")
        ]
        seen: set[str] = set()
        for token in tokens:
            if token in seen:
                return token
            seen.add(token)
        return None

    def _operand_duplicates(ir: Any) -> str | None:
        """Inspect binary operands independently, recursing into nested trees."""
        from iter_codex.standard_names.grammar_adapter import compose_canonical_ir

        for operator in getattr(ir, "operators", ()) or ():
            if _operator_kind(operator) != "binary":
                continue
            args = list(getattr(operator, "args", ()) or ())
            if len(args) != 2:
                break
            for argument in args:
                duplicate = _operand_duplicates(argument)
                if duplicate is not None:
                    return duplicate
            return None
        return _repeated_token(compose_canonical_ir(ir), _nonbase_field_compounds(ir))

    duplicate: str | None = None
    try:
        duplicate = _operand_duplicates(_parse_audit_ir(name))
    except (TypeError, ValueError):
        # Invalid/non-canonical names still receive the historical whole-name
        # lexical audit; parse failure must never become an admission bypass.
        duplicate = _repeated_token(name)

    if duplicate is not None:
        return [
            f"audit:repeated_token_check: name '{name}' contains "
            f"duplicated content token '{duplicate}' — likely tautology"
        ]
    return []


# Instrument tokens that indicate a diagnostic device
_STOKES_INSTRUMENTS = frozenset(
    {"polarimeter", "interferometer", "radiometer", "spectrometer"}
)

# Observable tokens that should not be bound to an instrument
_STOKES_OBSERVABLES = frozenset(
    {"stokes_vector", "stokes_parameter", "degree_of_polarization"}
)


def instrument_stokes_bind_check(candidate: dict[str, Any]) -> list[str]:
    """Flag Stokes observables coupled to an instrument token (NC-30 ext).

    Names like ``stokes_vector_of_polarimeter`` bind a measurement-frame
    quantity to a specific instrument. Prefer ``<quantity>_at_<locus>``
    or ``<quantity>_reconstructed`` instead.
    """
    name = str(candidate.get("id") or candidate.get("name") or "").strip().lower()
    if not name:
        return []

    has_instrument = any(instr in name for instr in _STOKES_INSTRUMENTS)
    has_observable = any(obs in name for obs in _STOKES_OBSERVABLES)

    if has_instrument and has_observable:
        return [
            f"audit:instrument_stokes_bind_check: name '{name}' — "
            f"instrument-bound Stokes parameter — consider "
            f"<quantity>_at_<locus> form (NC-30 pattern)"
        ]
    return []


def process_qualifier_check(candidate: dict[str, Any]) -> list[str]:
    """Flag over-qualified process tokens after ``due_to_``.

    Process tokens in ``due_to_<process>`` must be bare vocabulary entries.
    Appending spatial qualifiers (``_at_X``, ``_in_X``, ``_on_X``) to the
    process token produces an invalid compound that fails grammar validation.
    """
    name = str(candidate.get("id") or candidate.get("name") or "").strip().lower()
    if not name:
        return []

    due_to_idx = name.find("_due_to_")
    if due_to_idx < 0:
        return []

    process_tail = name[due_to_idx + len("_due_to_") :]
    if not process_tail:
        return []

    # Check for spatial qualifiers embedded in the process token
    spatial_patterns = [
        ("_at_", "at"),
        ("_in_", "in"),
        ("_on_", "on"),
        ("_for_", "for"),
    ]
    issues: list[str] = []
    for pattern, prep in spatial_patterns:
        if pattern in process_tail:
            bare_process = process_tail.split(pattern, 1)[0]
            qualifier = process_tail.split(pattern, 1)[1]
            issues.append(
                f"audit:process_qualifier_check: name '{name}' appends "
                f"'{prep}_{qualifier}' to process token '{bare_process}' "
                f"after 'due_to_'. Process tokens must be bare vocabulary "
                f"entries — move the qualifier to the subject prefix or "
                f"Region segment."
            )
    return issues


def preposition_physical_base_check(candidate: dict[str, Any]) -> list[str]:
    """Flag names whose ISN parse produces a ``physical_base`` starting with a preposition.

    When ISN grammar parses a name like ``normalized_of_particle_temperature``,
    it places ``normalized`` in the ``transformation`` slot and dumps
    ``of_particle_temperature`` into ``physical_base``.  A ``physical_base``
    starting with ``of_``, ``at_``, or ``due_to_`` is *always* a grammar
    defect — the preposition is a scope connector that leaked into the base
    because the name was mal-formed.  The correct form drops the preposition
    (e.g. ``normalized_particle_temperature``).

    Severity: critical — quarantines the candidate.
    """
    name = (candidate.get("id") or candidate.get("name") or "").strip()
    if not name:
        return []

    try:
        from imas_standard_names.grammar import parse_standard_name

        # Intentional flat projection: this audit inspects a malformed legacy
        # physical-base field after parsing and does not establish validity.
        parsed = parse_standard_name(name)
    except Exception:
        # Parse failure is handled by other checks
        return []

    pb = getattr(parsed, "physical_base", None) or ""
    _BAD_PREFIXES = ("of_", "at_", "due_to_")
    for prefix in _BAD_PREFIXES:
        if pb.startswith(prefix):
            clean = pb[len(prefix) :]
            return [
                f"audit:preposition_physical_base_check: ISN parse of "
                f"'{name}' yields physical_base='{pb}' — a base must "
                f"never start with a preposition. The correct base is "
                f"'{clean}' (drop the '{prefix}' connector)."
            ]
    return []


# =============================================================================
# Grammar-owned locus alias check
# =============================================================================


def _names_locus_alias(name: str, relation: str, alias: str) -> bool:
    """Whether ``name`` carries ``alias`` as a whole locus token.

    The advisory-alias fallback exists for names the parser refuses, so it
    reads the spelling alone. An alias names a token, so it matches only where
    the name ends or an underscore follows. A registered locus that merely
    begins with the alias — ``annulus_centreline`` beside ``annulus_centre`` —
    is not a use of the alias and must not be rewritten.
    """
    marker = f"_{relation}_{alias}"
    start = name.find(marker)
    if start < 0:
        return False
    end = start + len(marker)
    return end == len(name) or name[end] == "_"


def canonical_locus_check(candidate: dict[str, Any]) -> list[str]:
    """Flag public locus aliases and structurally proven relation mistakes.

    Every registered locus is authoritative and denotes its own concept.  An
    unregistered spelling is noncanonical only when ISN publishes it under
    ``grammar.advisory_aliases`` with a registered locus as its target.

    ISN also distinguishes intrinsic geometry (``of``) from fields evaluated
    at a position (``at``).  Until its physical-base registry publishes that
    semantic category, this audit quarantines only cases whose public parse
    fields prove field-evaluation structure, such as a species quantity or a
    projected field component.  It does not guess from a codex-owned base list.
    """
    name = (candidate.get("id") or candidate.get("name") or "").strip()
    if not name:
        return []

    registered_loci = _isn_locus_tokens()
    aliases = _isn_locus_advisory_aliases()
    alias: str | None = None
    canonical: str | None = None
    try:
        from iter_codex.standard_names.grammar_adapter import parse_canonical_name

        ir = parse_canonical_name(name).ir
        if ir.locus is None:
            return []
        locus_token = ir.locus.token
        if locus_token not in registered_loci:
            alias = locus_token
            canonical = aliases.get(alias)
        relation = str(getattr(ir.locus.relation, "value", ir.locus.relation))
        locus_type = str(getattr(ir.locus.type, "value", ir.locus.type))
        allowed_relations = _isn_locus_allowed_relations().get(locus_token)
        if (
            relation == "of"
            and locus_type == "position"
            and _has_field_evaluation_structure(name)
            and allowed_relations is not None
            and allowed_relations
            and relation != allowed_relations[0]
        ):
            corrected = name.replace(f"_of_{locus_token}", f"_at_{locus_token}")
            if corrected == name:
                return []
            return [
                f"audit:canonical_locus_check: name '{name}' has field-evaluation "
                f"structure but uses intrinsic-geometry relation '_of_'. "
                f"Rewrite as '{corrected}'."
            ]
    except Exception:
        for candidate_alias, candidate_canonical in sorted(
            aliases.items(), key=lambda item: len(item[0]), reverse=True
        ):
            if any(
                _names_locus_alias(name, relation, candidate_alias)
                for relation in _isn_locus_relations()
            ):
                alias = candidate_alias
                canonical = candidate_canonical
                break

    if alias is None or canonical is None:
        return []
    return [
        f"audit:canonical_locus_check: name '{name}' uses ISN advisory alias "
        f"locus token '{alias}' — the registered token is '{canonical}'. "
        f"Rewrite as '{name.replace(alias, canonical)}'."
    ]


def ggd_implementation_leakage_check(candidate: dict[str, Any]) -> list[str]:
    """Flag GGD implementation details leaking into description or documentation.

    Detects patterns like "on the GGD edge grid", "GGD mesh", "GGD subgrid"
    that describe storage implementation rather than physics. Bare "GGD" in
    valid physics context (e.g. "general grid description") is NOT flagged.

    Non-critical audit — adds to validation_issues as a warning so the
    review/refine cycle can address it.
    """
    issues: list[str] = []
    _patterns = [
        r"\bon\s+(?:the|a|an)\s+GGD\b",
        r"\bGGD\s+(?:grid|mesh|element|subgrid|surface|cell|edge|node)\b",
        r"\bunstructured\s+GGD\b",
        r"\bGGD\s+(?:data\s+)?structure\b",
    ]
    _compiled = [re.compile(p, re.IGNORECASE) for p in _patterns]

    for field in ("description", "documentation"):
        text = candidate.get(field) or ""
        for pat in _compiled:
            m = pat.search(text)
            if m:
                issues.append(
                    f"audit:ggd_leakage: {field} contains GGD implementation "
                    f"detail '{m.group()}'. Descriptions and documentation "
                    f"should describe physics, not storage implementation."
                )
                break  # one issue per field is sufficient
    return issues


# ---------------------------------------------------------------------------
# Corpus-level (family) audit
# ---------------------------------------------------------------------------

# DD axis leaves and their frame-independent ISN axis token. The ``z`` leaf is
# frame-dependent (Cartesian ``z`` vs cylindrical ``vertical``) and resolved by
# :func:`_axis_token_for_leaf`; mirrors families._SUFFIX_TO_AXIS.
_LEAF_TO_AXIS_TOKEN: dict[str, str] = {
    "x": "x",
    "y": "y",
    "r": "radial",
    "phi": "toroidal",
}
# All DD axis leaves this audit recognises (adds the frame-dependent ``z``).
_AXIS_LEAVES: frozenset[str] = frozenset({*_LEAF_TO_AXIS_TOKEN, "z"})
# Axis prefixes a component name may lead with (longest-first for matching).
_FAMILY_AXIS_PREFIXES: tuple[str, ...] = (
    "perpendicular",
    "toroidal",
    "poloidal",
    "parallel",
    "vertical",
    "radial",
    "x",
    "y",
    "z",
)
# A machine-frame vector uses exactly one of these axis-token triples: Cartesian
# (x, y, z) or cylindrical (radial, toroidal, vertical). ``vertical`` is the
# cylindrical Z; ``z`` is the Cartesian third axis — the two frames never mix.
_CANONICAL_AXIS_TRIPLES: tuple[frozenset[str], ...] = (
    frozenset({"x", "y", "z"}),
    frozenset({"radial", "toroidal", "vertical"}),
)


def _node_frame(leaves: set[str]) -> str:
    """Infer a DD vector node's coordinate frame from its leaf set.

    A cylindrical member (``r``/``phi``) makes the node cylindrical (``z`` →
    ``vertical``); a purely Cartesian node (``x``/``y``) is Cartesian (``z`` →
    ``z``); a lone ``z`` defaults to cylindrical.
    """
    if leaves & {"r", "phi"}:
        return "cylindrical"
    if leaves & {"x", "y"}:
        return "cartesian"
    return "cylindrical"


def _axis_token_for_leaf(leaf: str, frame: str) -> str | None:
    """Canonical ISN axis token for a DD leaf given its node's frame."""
    if leaf == "z":
        return "z" if frame == "cartesian" else "vertical"
    return _LEAF_TO_AXIS_TOKEN.get(leaf)


def _split_axis_carrier_locus(
    name: str,
) -> tuple[str | None, str, str | None]:
    """Split a component name into (axis prefix, base carrier, locus token)."""
    axis: str | None = None
    rest = name
    for pfx in _FAMILY_AXIS_PREFIXES:
        if name.startswith(pfx + "_"):
            axis = pfx
            rest = name[len(pfx) + 1 :]
            break
    of_i = rest.rfind("_of_")
    at_i = rest.rfind("_at_")
    i = max(of_i, at_i)
    if i >= 0:
        return axis, rest[:i], (rest[i + 4 :] or None)
    return axis, rest, None


def _strip_source_scheme(path: str) -> str:
    """Drop a ``dd:`` / ``signals:`` provenance scheme prefix from a source path."""
    for scheme in ("dd:", "signals:"):
        if path.startswith(scheme):
            return path[len(scheme) :]
    return path


def vector_family_consistency_check(names: list[dict[str, Any]]) -> list[str]:
    """Corpus-level audit: the components of one DD vector node must agree.

    A DD *vector node* is a parent whose children are the axis leaves
    ``x``/``y``/``z`` or ``r``/``phi``/``z``. This audit groups the provided
    standard names by that node — derived from each name's ``source_paths``
    (``dd_paths`` as a fallback) — and, for each node, verifies its component
    names:

    1. use the canonical axis token for their leaf — a ``z`` leaf is ``z`` in a
       Cartesian node (x, y, z) and ``vertical`` in a cylindrical node
       (r, phi, z) — and never conflate two axes on one name;
    2. agree on the shared **base carrier** (the name minus the axis prefix and
       any ``_of_``/``_at_`` locus);
    3. agree on the **locus token** (all bare, or all the same ``_of_<device>``);
    4. agree on **physics_domain**;
    5. draw their axis tokens from a single canonical triple (``x, y, z`` or
       ``radial, toroidal, vertical``) — never a mix of frames;
    6. carry **documentation** consistently — when any sibling of a node has
       non-empty ``documentation``, every sibling must. A name minted as an
       ``attached`` merge onto a stub, rather than freshly composed, is never
       handed to the docs pipeline and so can keep ``documentation=""``
       forever; because the merge target is picked by sort order, the gap
       lands on the last-sorted axis of a triple.

    Each disagreement is one tagged issue string. Unlike the per-candidate
    audits this runs over a name corpus, mirroring
    :func:`semantic_similarity_check`'s standalone signature.
    """
    from collections import defaultdict

    # node -> {name: {"leaves": set[str], "domain": Any, "documented": bool}}
    nodes: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for entry in names:
        name = (entry.get("id") or entry.get("name") or "").strip()
        if not name:
            continue
        domain = entry.get("physics_domain")
        documented = bool((entry.get("documentation") or "").strip())
        paths = entry.get("source_paths") or entry.get("dd_paths") or []
        if not isinstance(paths, (list, tuple)):
            continue
        for raw in paths:
            if not isinstance(raw, str):
                continue
            path = _strip_source_scheme(raw)
            segs = path.split("/")
            if len(segs) < 2:
                continue
            leaf = segs[-1]
            if leaf not in _AXIS_LEAVES:
                continue
            node = "/".join(segs[:-1])
            member = nodes[node].setdefault(
                name, {"leaves": set(), "domain": domain, "documented": documented}
            )
            member["leaves"].add(leaf)

    issues: list[str] = []
    for node in sorted(nodes):
        members = nodes[node]
        # The node's frame (Cartesian vs cylindrical) is read from all its axis
        # leaves, so a ``z`` leaf resolves to ``z`` or ``vertical`` consistently
        # across the family.
        node_leaves: set[str] = set()
        for info in members.values():
            node_leaves |= info["leaves"]
        frame = _node_frame(node_leaves)
        carriers: set[str] = set()
        loci: set[str | None] = set()
        domains: set[Any] = set()
        axis_tokens: set[str] = set()
        for name in sorted(members):
            info = members[name]
            axis, carrier, locus = _split_axis_carrier_locus(name)
            carriers.add(carrier)
            loci.add(locus)
            if info["domain"] is not None:
                domains.add(info["domain"])
            if axis is not None:
                axis_tokens.add(axis)

            # (1) canonical axis token / no axis conflation on one name.
            expected = {_axis_token_for_leaf(le, frame) for le in info["leaves"]}
            if len(expected) > 1:
                issues.append(
                    f"audit:vector_family_consistency_check: name '{name}' "
                    f"covers multiple axis leaves {sorted(info['leaves'])} of "
                    f"vector node '{node}' — each axis is a distinct component."
                )
            elif axis is None or axis not in expected:
                exp = next(iter(expected))
                z_hint = (
                    " ('z' names the Cartesian third axis; 'vertical' the "
                    "cylindrical Z)"
                    if "z" in info["leaves"]
                    else ""
                )
                issues.append(
                    f"audit:vector_family_consistency_check: name '{name}' "
                    f"(leaf {sorted(info['leaves'])} of node '{node}') must "
                    f"lead with the canonical axis token '{exp}'{z_hint}."
                )

        if len(members) < 2:
            continue  # agreement checks need 2+ components

        member_list = ", ".join(sorted(members))
        if len(carriers) > 1:
            issues.append(
                f"audit:vector_family_consistency_check: vector node '{node}' "
                f"components disagree on base carrier {sorted(carriers)} "
                f"({member_list})."
            )
        if len(loci) > 1:
            printable = sorted("<none>" if lo is None else lo for lo in loci)
            issues.append(
                f"audit:vector_family_consistency_check: vector node '{node}' "
                f"components disagree on locus {printable} ({member_list})."
            )
        if len(domains) > 1:
            issues.append(
                f"audit:vector_family_consistency_check: vector node '{node}' "
                f"components disagree on physics_domain {sorted(domains)} "
                f"({member_list})."
            )
        if axis_tokens and not any(
            axis_tokens <= triple for triple in _CANONICAL_AXIS_TRIPLES
        ):
            issues.append(
                f"audit:vector_family_consistency_check: vector node '{node}' "
                f"uses non-canonical axis triple {sorted(axis_tokens)} — expected "
                f"x, y, z or radial, toroidal, vertical ({member_list})."
            )

        # (6) documentation completeness: a sibling merged onto an existing
        # stub via 'attach' rather than freshly composed can carry
        # documentation="" indefinitely, since attach never regenerates
        # docs. Once any sibling in the node is documented, an undocumented
        # sibling is a defect, not a pending-generation state.
        documented = {n for n in members if members[n]["documented"]}
        undocumented = set(members) - documented
        if documented and undocumented:
            issues.append(
                f"audit:vector_family_consistency_check: vector node '{node}' "
                f"has documented siblings {sorted(documented)} but empty "
                f"documentation on {sorted(undocumented)} — an attach-only "
                f"merge likely skipped docs generation ({member_list})."
            )

    return issues


def dd_path_uniqueness_check(names: list[dict[str, Any]]) -> list[str]:
    """Corpus-level audit: one DD path carries exactly one standard name.

    A DD path attached to two accepted names is an attach error — the review
    of the 90 live duplicates classified 86/90 as generic-vs-specific double
    attaches or locus mismatches. Groups the provided names by each of their
    ``source_paths`` (``dd_paths`` fallback) and flags every path claimed by
    more than one name. Corpus-level signature, mirroring
    :func:`vector_family_consistency_check`.
    """
    from collections import defaultdict

    claims: dict[str, set[str]] = defaultdict(set)
    for entry in names:
        name = (entry.get("id") or entry.get("name") or "").strip()
        if not name:
            continue
        paths = entry.get("source_paths") or entry.get("dd_paths") or []
        if not isinstance(paths, (list, tuple)):
            continue
        for raw in paths:
            if isinstance(raw, str):
                claims[_strip_source_scheme(raw)].add(name)

    issues: list[str] = []
    for path in sorted(claims):
        holders = claims[path]
        if len(holders) > 1:
            issues.append(
                f"audit:dd_path_uniqueness_check: DD path '{path}' is attached "
                f"to {len(holders)} names ({', '.join(sorted(holders))}) — one "
                f"path carries exactly one standard name."
            )
    return issues


def run_audits(
    candidate: dict[str, Any],
    existing_sns_in_domain: list[dict[str, Any]] | None = None,
    source_path: str | None = None,
    source_cocos_type: str | None = None,
) -> list[str]:
    """Run all audits on a candidate and return tagged issue strings.

    Each returned string has the format ``"audit:<check_name>: <detail>"``.

    Args:
        candidate: Standard name candidate dict (must include ``id``,
            ``description``, ``documentation``, ``unit`` at minimum).
        existing_sns_in_domain: Precomputed list of existing SNs in the
            same domain for synonym checking. Each dict needs ``name``,
            ``description_embedding``, ``unit``.
        source_path: The original source DD path for provenance verb check.
        source_cocos_type: COCOS transformation type from the source path.

    Returns:
        List of tagged issue strings.
    """
    all_issues: list[str] = []

    all_issues.extend(latex_def_check(candidate))
    all_issues.extend(symbol_units_check(candidate))
    all_issues.extend(description_notation_check(candidate))
    all_issues.extend(placeholder_check(candidate))
    all_issues.extend(unit_validity_check(candidate))
    all_issues.extend(generic_noun_check(candidate))
    all_issues.extend(tautology_check(candidate))
    all_issues.extend(spectral_suffix_check(candidate))
    all_issues.extend(abbreviation_check(candidate))
    all_issues.extend(american_spelling_check(candidate))
    all_issues.extend(logarithmic_unit_prefix_check(candidate))
    all_issues.extend(name_description_consistency_check(candidate))
    all_issues.extend(description_verb_drift_check(candidate))
    all_issues.extend(structural_dim_tag_check(candidate))
    all_issues.extend(provenance_verb_check(candidate, source_path))
    all_issues.extend(synonym_check(candidate, existing_sns_in_domain or []))
    all_issues.extend(unit_dimension_check(candidate))
    all_issues.extend(name_unit_consistency_check(candidate, source_path))
    all_issues.extend(multi_subject_check(candidate))
    all_issues.extend(cocos_specificity_check(candidate, source_cocos_type))
    all_issues.extend(representation_artifact_check(candidate, source_path))
    all_issues.extend(causal_due_to_check(candidate))
    all_issues.extend(implicit_field_check(candidate))
    all_issues.extend(density_unit_consistency_check(candidate))
    all_issues.extend(position_coordinate_check(candidate))
    all_issues.extend(vector_field_component_check(candidate))
    all_issues.extend(segment_order_check(candidate))
    all_issues.extend(aggregator_order_check(candidate))
    all_issues.extend(diamagnetic_component_check(candidate))
    all_issues.extend(amplitude_of_prefix_check(candidate))
    all_issues.extend(mode_number_suffix_check(candidate))
    all_issues.extend(cumulative_prefix_check(candidate))
    all_issues.extend(pulse_schedule_reference_check(candidate, source_path))
    all_issues.extend(ratio_binary_operator_check(candidate))
    all_issues.extend(instrument_owned_observable_check(candidate))
    all_issues.extend(profile_suffix_check(candidate))
    all_issues.extend(repeated_token_check(candidate))
    all_issues.extend(adjacent_duplicate_token_check(candidate))
    all_issues.extend(instrument_stokes_bind_check(candidate))
    all_issues.extend(process_qualifier_check(candidate))
    all_issues.extend(preposition_physical_base_check(candidate))
    all_issues.extend(canonical_locus_check(candidate))
    all_issues.extend(ggd_implementation_leakage_check(candidate))
    all_issues.extend(
        naming_rule_check(candidate, _sibling_names(existing_sns_in_domain))
    )

    return all_issues


def _sibling_names(
    existing_sns_in_domain: list[dict[str, Any]] | None,
) -> list[str]:
    """The names a candidate's duplicate read is judged against."""
    return [
        str(item.get("name") or item.get("id") or "")
        for item in (existing_sns_in_domain or [])
        if item.get("name") or item.get("id")
    ]


def has_critical_audit_failure(issues: list[str]) -> bool:
    """Return True if any issue is from a critical audit check."""
    for issue in issues:
        for check in CRITICAL_CHECKS:
            if f"audit:{check}:" in issue:
                return True
    return False


def derived_parent_structural_check(name: str, children: list[str]) -> list[str]:
    """Structural admission for a derived family parent (a partial name).

    A derived family parent is a deliberately partial name peeled from its
    children: ``internal_state_energy_flux`` generalises over the species
    subject that each concrete child (``deuterium_internal_state_energy_flux``,
    …) carries; ``magnetic_field`` generalises over the projection axis of its
    ``radial_magnetic_field`` / ``toroidal_magnetic_field`` children. Such a
    parent is NOT required to parse as a standalone full name — the peel
    legitimately drops the very segment (subject, projection, …) a complete
    name would have to carry, so the full-name grammar round-trip that gates
    standalone names is the wrong instrument for it.

    What a derived parent MUST satisfy is the structural contract that
    justifies materialising it:

    - it groups at least one child via ``HAS_PARENT`` — an orphan parent
      generalises nothing and is residue;
    - it is a genuine generalisation of a child — every token of the parent
      appears in at least one child, so the parent is a peel of a real family
      member rather than an unrelated string. Token *set* containment (not
      ordered subsequence) is used because qualifier binding can reorder tokens
      between a child and its peeled parent.

    Returns critical ``audit:derived_parent_structure_check`` issues when either
    clause is broken — the missed-acceptance-gate signal is preserved for a
    genuinely malformed parent — or ``[]`` when the parent is a sound peel.
    """
    parent = (name or "").strip()
    if not parent:
        return ["audit:derived_parent_structure_check: empty parent name"]

    child_ids = [c for c in (children or []) if c]
    if not child_ids:
        return [
            f"audit:derived_parent_structure_check: derived parent {parent!r} "
            "has no HAS_PARENT children — it generalises nothing"
        ]

    parent_tokens = set(parent.split("_"))
    if not any(parent_tokens <= set(child.split("_")) for child in child_ids):
        sample = ", ".join(sorted(child_ids)[:3])
        return [
            f"audit:derived_parent_structure_check: derived parent {parent!r} is "
            f"not a token-generalisation of any child ({sample}) — the peel is "
            "inconsistent with the family it heads"
        ]

    return []


# =============================================================================
# Semantic similarity gate (post-embed)
# =============================================================================


def semantic_similarity_check(
    name: str,
    description: str | None,
    *,
    critical_threshold: float | None = None,
    warning_threshold: float | None = None,
) -> tuple[float | None, list[str]]:
    """Compute cosine similarity between name-as-text and description.

    This check catches semantically ambiguous names where the name alone
    does not convey what is being measured (e.g. ``co_passing_density`` —
    density of what?).

    Both embeddings are computed fresh from the raw text fields using the
    project embedding server.  The stored ``sn.embedding`` is NOT used
    because its format (``"name — description"``) conflates name and
    description semantics.

    Args:
        name: The standard name string (e.g. ``"co_passing_density"``).
        description: The short description text.
        critical_threshold: Override for quarantine threshold.
        warning_threshold: Override for advisory threshold.

    Returns:
        ``(similarity, issues)`` — similarity is None on embed failure.
        Issues are tagged strings for ``validation_issues``.
    """
    from iter_codex.standard_names.defaults import (
        SEMANTIC_SIM_CRITICAL,
        SEMANTIC_SIM_WARNING,
    )

    crit = (
        critical_threshold if critical_threshold is not None else SEMANTIC_SIM_CRITICAL
    )
    warn = warning_threshold if warning_threshold is not None else SEMANTIC_SIM_WARNING

    if not description or not description.strip():
        return None, []

    name_text = name.replace("_", " ")
    desc_text = description[:500]

    try:
        from iter_codex.embeddings.description import embed_descriptions_batch

        items = [
            {"id": "name", "_text": name_text},
            {"id": "desc", "_text": desc_text},
        ]
        embed_descriptions_batch(items, text_field="_text")
        name_emb = items[0].get("embedding")
        desc_emb = items[1].get("embedding")
        if name_emb is None or desc_emb is None:
            logger.debug("semantic_similarity_check: embed returned None for %s", name)
            return None, []
    except Exception:
        logger.debug(
            "semantic_similarity_check: embed failed for %s", name, exc_info=True
        )
        return None, []

    name_vec = np.asarray(name_emb, dtype=np.float32)
    desc_vec = np.asarray(desc_emb, dtype=np.float32)
    norm_n = np.linalg.norm(name_vec)
    norm_d = np.linalg.norm(desc_vec)
    if norm_n < 1e-8 or norm_d < 1e-8:
        return None, []

    sim = float(np.dot(name_vec, desc_vec) / (norm_n * norm_d))

    issues: list[str] = []
    if sim < crit:
        issues.append(
            f"audit:semantic_similarity_check: "
            f"sim={sim:.3f} below critical threshold {crit:.2f} — "
            f"name is semantically ambiguous"
        )
    elif sim < warn:
        issues.append(
            f"audit:semantic_similarity_check_warning: "
            f"sim={sim:.3f} below warning threshold {warn:.2f} — "
            f"name may be semantically ambiguous"
        )

    return sim, issues


# ---------------------------------------------------------------------------
# Graph-side gate audits (live catalog, read-only)
# ---------------------------------------------------------------------------

#: Flux-surface reduction operator prefixes gated by the ISN grammar
#: (constant_on_flux_surface bases reject them — the reduction of a flux
#: function is a no-op). Used to pre-filter the live catalog cheaply before
#: running the authoritative ISN parse.
_FLUX_SURFACE_REDUCTION_TOKENS: tuple[str, ...] = (
    "flux_surface_averaged",
    "maximum_over_flux_surface",
    "minimum_over_flux_surface",
)


def find_flux_surface_reduction_violations(*, gc=None) -> list[dict[str, Any]]:
    """Return live names rejected by the flux-surface-reduction grammar gate.

    A live (non-superseded, non-exhausted) name carrying a flux-surface
    reduction operator on a base flagged ``constant_on_flux_surface`` in the
    ISN vocabulary (safety factor, magnetic shear, flux labels, pressure) is
    a no-op composition the grammar can no longer mint; any survivor in the
    graph is legacy debt to supersede. Read-only diagnostic.
    """
    from iter_codex.graph.client import GraphClient  # noqa: PLC0415
    from iter_codex.standard_names.grammar_adapter import (  # noqa: PLC0415
        parse_canonical_name,
    )

    owns = gc is None
    gc = gc or GraphClient()
    try:
        rows = (
            gc.query(
                """
                MATCH (n:StandardName)
                WHERE NOT coalesce(n.name_stage, '') IN ['superseded', 'exhausted']
                  AND any(tok IN $tokens WHERE n.id CONTAINS tok)
                RETURN n.id AS id, n.name_stage AS name_stage
                ORDER BY n.id
                """,
                tokens=list(_FLUX_SURFACE_REDUCTION_TOKENS),
            )
            or []
        )
    finally:
        if owns:
            gc.close()

    violations: list[dict[str, Any]] = []
    for row in rows:
        try:
            parse_canonical_name(row["id"])
        except ValueError as exc:
            if "constant on a flux surface" in str(exc):
                violations.append(
                    {
                        "id": row["id"],
                        "name_stage": row.get("name_stage"),
                        "reason": str(exc),
                    }
                )
        except Exception:  # noqa: BLE001 - other parse failures are not this gate
            continue
    return violations


def find_removed_dd_sources(*, gc=None) -> list[dict[str, Any]]:
    """Return live names still fed by a DD path absent from the current DD.

    The DD build stamps IMASNodes absent from the current DD version as
    ``lifecycle_status='removed'`` and extraction excludes them, so any live
    name whose source resolves through a removed node is legacy debt from a
    pre-gate extract — re-anchor it to the renamed path or retire it.
    Read-only diagnostic.
    """
    from iter_codex.graph.client import GraphClient  # noqa: PLC0415

    owns = gc is None
    gc = gc or GraphClient()
    try:
        return list(
            gc.query(
                """
                MATCH (s:StandardNameSource {source_type:'dd'})-[:PRODUCED_NAME]->(n:StandardName)
                WHERE NOT coalesce(n.name_stage, '') IN ['superseded', 'exhausted']
                MATCH (l:IMASNode {id: s.source_id})
                WHERE l.lifecycle_status = 'removed'
                RETURN n.id AS id, s.id AS source_id, l.renamed_to AS renamed_to
                ORDER BY n.id
                """
            )
            or []
        )
    finally:
        if owns:
            gc.close()


SIGN_CONVENTION_REPAIR_MANIFEST_SCHEMA = (
    "iter-codex.sign-convention-document-repair-manifest.v1"
)
SIGN_CONVENTION_REPAIR_RECEIPT_SCHEMA = (
    "iter-codex.sign-convention-document-repair-receipt.v1"
)
COCOS_TRANSFORMATION_REPAIR_MANIFEST_SCHEMA = (
    "iter-codex.cocos-transformation-metadata-repair-manifest.v1"
)
COCOS_TRANSFORMATION_REPAIR_RECEIPT_SCHEMA = (
    "iter-codex.cocos-transformation-metadata-repair-receipt.v1"
)
_SIGN_CONVENTION_TEXT_RE = re.compile(r"\bsign\s+convention\b", re.IGNORECASE)
_LOWERCASE_SHA256_RE = re.compile(r"[0-9a-f]{64}")


class SignConventionRepairConflict(RuntimeError):
    """The signed document-repair closure changed before mutation."""


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _strip_final_sign_convention_paragraph(
    documentation: str,
) -> tuple[str, str, str]:
    """Remove exactly one final sign-convention paragraph.

    Returns ``(kept_prefix, paragraph_separator, removed_paragraph)``.  The
    prefix is byte-for-byte unchanged.  Refusing any other shape prevents a
    broad prose rewrite from hiding inside this deterministic repair.
    """
    separators = list(re.finditer(r"\n[ \t]*\n", documentation))
    paragraphs = re.split(r"\n[ \t]*\n", documentation)
    sign_paragraphs = [
        index
        for index, paragraph in enumerate(paragraphs)
        if _SIGN_CONVENTION_TEXT_RE.search(paragraph)
    ]
    if sign_paragraphs != [len(paragraphs) - 1] or not separators:
        raise ValueError(
            "documentation must contain exactly one final sign-convention paragraph"
        )
    separator = separators[-1]
    kept = documentation[: separator.start()]
    removed = documentation[separator.end() :]
    if not kept or not removed:
        raise ValueError("sign-convention paragraph removal would empty the document")
    return kept, documentation[separator.start() : separator.end()], removed


def _sign_convention_repair_authority(
    query_handle: Any,
    name_ids: list[str],
    metadata_clear_ids: set[str],
    excluded_ids: list[str],
    reason: str,
) -> tuple[
    dict[str, Any],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, str]],
]:
    rows = query_handle.query(
        """
        // sign-convention repair authority
        UNWIND $name_ids AS requested_id
        OPTIONAL MATCH (sn:StandardName {id: requested_id})
        RETURN requested_id,
               elementId(sn) AS element_id,
               sn.documentation AS documentation,
               sn.docs_stage AS docs_stage,
               sn.name_stage AS name_stage,
               sn.cocos_transformation_type AS transformation_type,
               sn.cocos AS cocos,
               sn.claimed_at IS NOT NULL AS has_claimed_at,
               sn.claim_token IS NOT NULL AS has_claim_token,
               CASE WHEN sn IS NULL THEN [] ELSE
                 [(sn)-[edge:HAS_COCOS]->(convention:COCOS) |
                   {element_id: elementId(edge), cocos_id: convention.id}]
               END AS cocos_edges
        ORDER BY requested_id
        """,
        name_ids=name_ids,
    )
    participants: list[dict[str, Any]] = []
    actions: list[dict[str, Any]] = []
    already_clean: list[dict[str, Any]] = []
    refusals: list[dict[str, str]] = []
    for raw in rows:
        row = dict(raw)
        requested_id = str(row["requested_id"])
        documentation = row.get("documentation")
        edges = sorted(
            (dict(edge) for edge in row.get("cocos_edges") or []),
            key=lambda edge: (str(edge["cocos_id"]), str(edge["element_id"])),
        )
        participant = {
            "id": requested_id,
            "element_id": row.get("element_id"),
            "docs_stage": row.get("docs_stage"),
            "name_stage": row.get("name_stage"),
            "transformation_type": row.get("transformation_type"),
            "cocos": row.get("cocos"),
            "has_claimed_at": bool(row.get("has_claimed_at")),
            "has_claim_token": bool(row.get("has_claim_token")),
            "cocos_edges": edges,
            "documentation_sha256": (
                _sha256_text(documentation) if isinstance(documentation, str) else None
            ),
            "documentation_chars": (
                len(documentation) if isinstance(documentation, str) else None
            ),
        }
        participants.append(participant)
        refusal: str | None = None
        if row.get("element_id") is None:
            refusal = "standard name does not exist"
        elif row.get("docs_stage") != "accepted":
            refusal = "documentation is not accepted"
        elif row.get("has_claimed_at") or row.get("has_claim_token"):
            refusal = "standard name has an active claim"
        elif row.get("transformation_type") != "one_like":
            refusal = "transformation type is not the diagnosed invariant class"
        elif row.get("cocos") != 17:
            refusal = "scalar COCOS authority is not exactly 17"
        elif len(edges) != 1 or edges[0].get("cocos_id") != 17:
            refusal = "HAS_COCOS authority is not exactly one edge to COCOS 17"
        elif not isinstance(documentation, str):
            refusal = "documentation is unavailable"

        has_sign_convention = bool(
            isinstance(documentation, str)
            and _SIGN_CONVENTION_TEXT_RE.search(documentation)
        )
        if refusal is None and not has_sign_convention:
            already_clean.append(
                {
                    "id": requested_id,
                    "element_id": row["element_id"],
                    "documentation_sha256": _sha256_text(documentation),
                    "documentation_chars": len(documentation),
                    "transformation_type": row["transformation_type"],
                    "cocos": row["cocos"],
                    "cocos_ids": [edge["cocos_id"] for edge in edges],
                }
            )
            continue
        if refusal is None:
            try:
                kept, separator, removed = _strip_final_sign_convention_paragraph(
                    documentation
                )
            except ValueError as exc:
                refusal = str(exc)
        if refusal is not None:
            refusals.append({"id": requested_id, "reason": refusal})
            continue

        clear_metadata = requested_id in metadata_clear_ids
        removed_suffix = separator + removed
        actions.append(
            {
                "id": requested_id,
                "element_id": row["element_id"],
                "documentation_before": documentation,
                "documentation_after": kept,
                "documentation_before_sha256": _sha256_text(documentation),
                "documentation_after_sha256": _sha256_text(kept),
                "documentation_chars_before": len(documentation),
                "documentation_chars_after": len(kept),
                "character_delta": len(removed_suffix),
                "removed_paragraph_chars": len(removed),
                "paragraph_separator_chars": len(separator),
                "removed_suffix": removed_suffix,
                "removed_suffix_sha256": _sha256_text(removed_suffix),
                "prefix_preserved": documentation.startswith(kept)
                and documentation[len(kept) :] == removed_suffix,
                "clear_transformation_metadata": clear_metadata,
                "prior_transformation_type": row["transformation_type"],
                "prior_cocos": row["cocos"],
                "prior_cocos_edges": edges,
            }
        )

    action_manifest = [
        {
            key: value
            for key, value in action.items()
            if key
            not in {
                "documentation_before",
                "documentation_after",
                "removed_suffix",
            }
        }
        for action in actions
    ]
    manifest = {
        "schema": SIGN_CONVENTION_REPAIR_MANIFEST_SCHEMA,
        "operation": "repair_invariant_sign_convention_documents",
        "reason": reason,
        "name_ids": name_ids,
        "metadata_clear_ids": sorted(metadata_clear_ids),
        "excluded_regeneration_ids": excluded_ids,
        "participants": participants,
        "actions": action_manifest,
        "already_clean": already_clean,
        "refusals": sorted(refusals, key=lambda item: (item["id"], item["reason"])),
    }
    return manifest, actions, already_clean, manifest["refusals"]


def _sign_convention_repair_counts(
    name_ids: list[str],
    actions: list[dict[str, Any]],
    already_clean: list[dict[str, Any]],
    refusals: list[dict[str, str]],
    metadata_clear_ids: set[str],
) -> dict[str, int | float]:
    return {
        "requested": len(name_ids),
        "admitted": len(actions),
        "already_clean": len(already_clean),
        "covered": len(actions) + len(already_clean),
        "refused": len(refusals),
        "documents_to_strip": len(actions),
        "documents_only": len(actions) - len(metadata_clear_ids),
        "metadata_to_clear": len(metadata_clear_ids),
        "total_character_delta": sum(action["character_delta"] for action in actions),
        "maximum_character_delta": max(
            (action["character_delta"] for action in actions), default=0
        ),
        "model_spend_usd": 0.0,
    }


def _sign_convention_postconditions(
    query_handle: Any,
    actions: list[dict[str, Any]],
) -> list[dict[str, str]]:
    rows = query_handle.query(
        """
        // sign-convention repair postconditions
        UNWIND $name_ids AS requested_id
        OPTIONAL MATCH (sn:StandardName {id: requested_id})
        RETURN requested_id,
               sn.documentation AS documentation,
               sn.cocos_transformation_type AS transformation_type,
               sn.cocos AS cocos,
               CASE WHEN sn IS NULL THEN [] ELSE
                 [(sn)-[:HAS_COCOS]->(convention:COCOS) | convention.id]
               END AS cocos_ids
        ORDER BY requested_id
        """,
        name_ids=[action["id"] for action in actions],
    )
    expected = {action["id"]: action for action in actions}
    failures: list[dict[str, str]] = []
    if len(rows) != len(actions):
        failures.append({"id": "*", "reason": "postcondition row count changed"})
        return failures
    for raw in rows:
        row = dict(raw)
        action = expected.get(str(row["requested_id"]))
        if action is None:
            failures.append(
                {"id": str(row["requested_id"]), "reason": "unexpected target row"}
            )
            continue
        if row.get("documentation") != action["documentation_after"]:
            failures.append(
                {"id": action["id"], "reason": "documentation postcondition failed"}
            )
        if action["clear_transformation_metadata"]:
            if (
                row.get("transformation_type") is not None
                or row.get("cocos") is not None
                or row.get("cocos_ids")
            ):
                failures.append(
                    {
                        "id": action["id"],
                        "reason": "metadata clear postcondition failed",
                    }
                )
        elif (
            row.get("transformation_type") != action["prior_transformation_type"]
            or row.get("cocos") != action["prior_cocos"]
            or row.get("cocos_ids") != [17]
        ):
            failures.append(
                {"id": action["id"], "reason": "invariant metadata changed"}
            )
    return failures


@retry_on_deadlock()
def repair_invariant_sign_convention_documents(
    name_ids: list[str],
    *,
    metadata_clear_ids: list[str],
    excluded_regeneration_ids: list[str],
    reason: str,
    apply: bool = False,
    manifest_sha256: str | None = None,
    run_id: str | None = None,
    gc: Any | None = None,
) -> dict[str, Any]:
    """Preview or atomically strip unsupported sign-convention paragraphs.

    The preview signs exact document hashes, graph element identities, COCOS
    state, and per-document character deltas.  Apply re-derives that complete
    closure under write locks and refuses drift.  Metadata is cleared only for
    the explicitly authorized subset; the regeneration-required identities are
    recorded in the receipt and cannot enter the mutation cohort.
    """
    from iter_codex.graph.client import GraphClient  # noqa: PLC0415
    from iter_codex.standard_names.graph_store.graph_foundation import _TransactionQuery
    from iter_codex.standard_names.graph_store.graph_review_persistence import (
        _authority_payload_hash,
    )

    requested = sorted(set(name_ids))
    metadata_clear = set(metadata_clear_ids)
    excluded = sorted(set(excluded_regeneration_ids))
    if not requested or len(requested) != len(name_ids):
        raise ValueError("sign-convention repair requires unique target ids")
    if len(metadata_clear) != len(metadata_clear_ids):
        raise ValueError("metadata-clear ids must be unique")
    if not metadata_clear <= set(requested):
        raise ValueError("metadata-clear ids must be a subset of target ids")
    if set(requested) & set(excluded):
        raise ValueError("regeneration-required identities cannot be repair targets")
    if not excluded:
        raise ValueError("regeneration-required identities must be named")
    if not reason.strip():
        raise ValueError("sign-convention repair requires a non-empty reason")
    if apply and manifest_sha256 is None:
        raise ValueError("apply requires manifest_sha256")
    if manifest_sha256 is not None and not _LOWERCASE_SHA256_RE.fullmatch(
        manifest_sha256
    ):
        raise ValueError("manifest_sha256 must be a lowercase SHA-256 digest")

    event_id = (
        f"sn-change:sign-convention-document-repair:{manifest_sha256}"
        if manifest_sha256
        else None
    )
    owns = gc is None
    client: Any = GraphClient() if owns else gc
    try:
        with client.session() as session:
            transaction = session.begin_transaction()
            query_handle = _TransactionQuery(transaction)
            try:
                if apply:
                    replay_rows = query_handle.query(
                        """
                        // sign-convention repair replay
                        OPTIONAL MATCH (change:StandardNameChange {id: $event_id})
                        RETURN change.to_name AS postconditions_json
                        """,
                        event_id=event_id,
                    )
                    postconditions_json = (
                        replay_rows[0].get("postconditions_json")
                        if replay_rows
                        else None
                    )
                    if postconditions_json is not None:
                        recorded = json.loads(postconditions_json)
                        if sorted(recorded) != requested:
                            raise SignConventionRepairConflict(
                                "recorded repair covers a different target set"
                            )
                        current = query_handle.query(
                            """
                            // sign-convention repair replay postconditions
                            UNWIND $name_ids AS requested_id
                            MATCH (sn:StandardName {id: requested_id})
                            RETURN requested_id,
                                   sn.documentation AS documentation,
                                   sn.cocos_transformation_type AS transformation_type,
                                   sn.cocos AS cocos,
                                   [(sn)-[:HAS_COCOS]->(c:COCOS) | c.id] AS cocos_ids
                            ORDER BY requested_id
                            """,
                            name_ids=requested,
                        )
                        if len(current) != len(requested) or any(
                            _sha256_text(row["documentation"])
                            != recorded[row["requested_id"]]["documentation_sha256"]
                            or row.get("transformation_type")
                            != recorded[row["requested_id"]]["transformation_type"]
                            or row.get("cocos")
                            != recorded[row["requested_id"]]["cocos"]
                            or row.get("cocos_ids")
                            != recorded[row["requested_id"]]["cocos_ids"]
                            for row in current
                        ):
                            raise SignConventionRepairConflict(
                                "recorded repair has lost its postcondition"
                            )
                        transaction.rollback()
                        return {
                            "schema": SIGN_CONVENTION_REPAIR_RECEIPT_SCHEMA,
                            "outcome": "already_applied",
                            "changed": 0,
                            "manifest_sha256": manifest_sha256,
                            "model_spend_usd": 0.0,
                            "excluded_regeneration_ids": excluded,
                        }

                manifest, actions, already_clean, refusals = (
                    _sign_convention_repair_authority(
                        query_handle, requested, metadata_clear, excluded, reason
                    )
                )
                computed_hash = _authority_payload_hash(manifest)
                counts = _sign_convention_repair_counts(
                    requested, actions, already_clean, refusals, metadata_clear
                )
                if apply and computed_hash != manifest_sha256:
                    raise SignConventionRepairConflict(
                        "fresh sign-convention manifest does not match signed hash"
                    )
                if refusals:
                    transaction.rollback()
                    return {
                        "schema": SIGN_CONVENTION_REPAIR_RECEIPT_SCHEMA,
                        "outcome": "refused",
                        "changed": 0,
                        "would_change": 0,
                        "counts": counts,
                        "refusals": refusals,
                        "manifest": manifest,
                        "manifest_sha256": computed_hash,
                        "excluded_regeneration_ids": excluded,
                    }
                if not apply:
                    transaction.rollback()
                    return {
                        "schema": SIGN_CONVENTION_REPAIR_RECEIPT_SCHEMA,
                        "outcome": "would_apply",
                        "changed": 0,
                        "would_change": len(actions),
                        "counts": counts,
                        "refusals": [],
                        "manifest": manifest,
                        "manifest_sha256": computed_hash,
                        "excluded_regeneration_ids": excluded,
                    }

                locked = query_handle.query(
                    """
                    // sign-convention repair lock
                    UNWIND $element_ids AS expected
                    MATCH (sn:StandardName) WHERE elementId(sn) = expected
                    SET sn.documentation = sn.documentation
                    RETURN collect(elementId(sn)) AS element_ids
                    """,
                    element_ids=[
                        participant["element_id"]
                        for participant in manifest["participants"]
                    ],
                )
                if sorted(locked[0].get("element_ids") or []) != sorted(
                    participant["element_id"]
                    for participant in manifest["participants"]
                ):
                    raise SignConventionRepairConflict(
                        "document target set changed while locking"
                    )
                (
                    locked_manifest,
                    locked_actions,
                    locked_clean,
                    locked_refusals,
                ) = _sign_convention_repair_authority(
                    query_handle, requested, metadata_clear, excluded, reason
                )
                if (
                    locked_refusals
                    or _authority_payload_hash(locked_manifest) != computed_hash
                ):
                    raise SignConventionRepairConflict(
                        "sign-convention authority changed while acquiring locks"
                    )
                actions = locked_actions
                already_clean = locked_clean

                updated = query_handle.query(
                    """
                    // sign-convention repair documentation mutation
                    UNWIND $rows AS expected
                    MATCH (sn:StandardName {id: expected.id})
                    WHERE elementId(sn) = expected.element_id
                      AND sn.docs_stage = 'accepted'
                      AND sn.claimed_at IS NULL
                      AND sn.claim_token IS NULL
                      AND sn.documentation = expected.documentation_before
                    SET sn.updated_at = datetime(),
                        sn.documentation = expected.documentation_after
                    RETURN collect(sn.id) AS ids
                    """,
                    rows=actions,
                )
                if sorted(updated[0].get("ids") or []) != sorted(
                    action["id"] for action in actions
                ):
                    raise SignConventionRepairConflict(
                        "documentation compare-and-set changed"
                    )

                metadata_actions = [
                    action
                    for action in actions
                    if action["clear_transformation_metadata"]
                ]
                if metadata_actions:
                    cleared = query_handle.query(
                        """
                        // sign-convention repair metadata mutation
                        UNWIND $rows AS expected
                        MATCH (sn:StandardName {id: expected.id})
                        WHERE elementId(sn) = expected.element_id
                          AND sn.cocos_transformation_type =
                              expected.prior_transformation_type
                          AND sn.cocos = expected.prior_cocos
                        MATCH (sn)-[edge:HAS_COCOS]->(:COCOS {id: 17})
                        WHERE elementId(edge) =
                              expected.prior_cocos_edges[0].element_id
                        SET sn.updated_at = datetime(),
                            sn.cocos_transformation_type = null,
                            sn.cocos = null
                        DELETE edge
                        RETURN collect(sn.id) AS ids
                        """,
                        rows=metadata_actions,
                    )
                    if sorted(cleared[0].get("ids") or []) != sorted(metadata_clear):
                        raise SignConventionRepairConflict(
                            "metadata compare-and-clear changed"
                        )

                postcondition_failures = _sign_convention_postconditions(
                    query_handle, actions
                )
                if postcondition_failures:
                    raise SignConventionRepairConflict(
                        "repair postconditions failed: "
                        + json.dumps(postcondition_failures, sort_keys=True)
                    )

                removed_suffixes = {
                    action["id"]: action["removed_suffix"] for action in actions
                }
                postconditions = {
                    action["id"]: {
                        "documentation_sha256": action["documentation_after_sha256"],
                        "transformation_type": (
                            None
                            if action["clear_transformation_metadata"]
                            else action["prior_transformation_type"]
                        ),
                        "cocos": (
                            None
                            if action["clear_transformation_metadata"]
                            else action["prior_cocos"]
                        ),
                        "cocos_ids": (
                            [] if action["clear_transformation_metadata"] else [17]
                        ),
                    }
                    for action in actions
                }
                postconditions.update(
                    {
                        row["id"]: {
                            "documentation_sha256": row["documentation_sha256"],
                            "transformation_type": row["transformation_type"],
                            "cocos": row["cocos"],
                            "cocos_ids": row["cocos_ids"],
                        }
                        for row in already_clean
                    }
                )
                change_rows = query_handle.query(
                    """
                    // sign-convention repair durable receipt
                    CREATE (change:StandardNameChange {
                      id: $event_id,
                      from_name: $removed_suffixes_json,
                      to_name: $postconditions_json,
                      operation: 'repair_invariant_sign_convention_documents',
                      reason: $reason,
                      origin: 'deterministic_documentation_audit',
                      run_id: $run_id,
                      changed_at: datetime(),
                      internal: true,
                      manifest_sha256: $manifest_sha256})
                    WITH change
                    UNWIND $name_ids AS name_id
                    MATCH (sn:StandardName {id: name_id})
                    MERGE (sn)-[:HAS_INTERNAL_CHANGE]->(change)
                    RETURN DISTINCT change.id AS change_id
                    """,
                    event_id=f"sn-change:sign-convention-document-repair:{computed_hash}",
                    removed_suffixes_json=json.dumps(
                        removed_suffixes, sort_keys=True, separators=(",", ":")
                    ),
                    postconditions_json=json.dumps(
                        postconditions, sort_keys=True, separators=(",", ":")
                    ),
                    reason=reason,
                    run_id=run_id,
                    manifest_sha256=computed_hash,
                    name_ids=[action["id"] for action in actions],
                )
                if len(change_rows) != 1:
                    raise SignConventionRepairConflict(
                        "repair receipt was not written exactly once"
                    )
                transaction.commit()
                return {
                    "schema": SIGN_CONVENTION_REPAIR_RECEIPT_SCHEMA,
                    "outcome": "applied",
                    "changed": len(actions),
                    "counts": counts,
                    "refusals": [],
                    "manifest": manifest,
                    "manifest_sha256": computed_hash,
                    "change_id": change_rows[0]["change_id"],
                    "excluded_regeneration_ids": excluded,
                }
            except BaseException:
                if not transaction.closed:
                    transaction.rollback()
                raise
    finally:
        if owns:
            client.close()


def _cocos_transformation_repair_authority(
    query_handle: Any,
    name_id: str,
    expected_before: str,
    expected_after: str,
    reason: str,
) -> dict[str, Any]:
    from iter_codex.standard_names.graph_store.graph_lineage import (
        _eligible_derived_parent_unit_children,
    )

    rows = query_handle.query(
        """
        // COCOS transformation metadata repair authority
        OPTIONAL MATCH (sn:StandardName {id: $name_id})
        CALL (sn) {
          OPTIONAL MATCH (child:StandardName)-[edge:HAS_PARENT]->(sn)
          RETURN collect(CASE WHEN child IS NULL THEN null ELSE {
            id: child.id,
            element_id: elementId(child),
            edge_element_id: elementId(edge),
            name_stage: child.name_stage,
            unit: child.unit,
            cocos: child.cocos_transformation_type,
            op_kind: edge.operator_kind
          } END) AS child_data
        }
        RETURN elementId(sn) AS element_id,
               sn.documentation AS documentation,
               sn.docs_stage AS docs_stage,
               sn.name_stage AS name_stage,
               sn.origin AS origin,
               sn.cocos_transformation_type AS transformation_type,
               sn.cocos AS cocos,
               sn.claimed_at IS NOT NULL AS has_claimed_at,
               sn.claim_token IS NOT NULL AS has_claim_token,
               CASE WHEN sn IS NULL THEN [] ELSE
                 [(sn)-[edge:HAS_COCOS]->(convention:COCOS) |
                   {element_id: elementId(edge), cocos_id: convention.id}]
               END AS cocos_edges,
               child_data
        """,
        name_id=name_id,
    )
    if len(rows) != 1:
        raise SignConventionRepairConflict(
            "COCOS transformation authority did not return exactly one row"
        )
    row = dict(rows[0])
    documentation = row.get("documentation")
    edges = sorted(
        (dict(edge) for edge in row.get("cocos_edges") or []),
        key=lambda edge: (str(edge["cocos_id"]), str(edge["element_id"])),
    )
    children = sorted(
        (dict(child) for child in row.get("child_data") or []),
        key=lambda child: (str(child["id"]), str(child["edge_element_id"])),
    )
    eligible = _eligible_derived_parent_unit_children(name_id, children)
    child_classes = sorted(
        {str(child["cocos"]) for child in eligible if child.get("cocos") is not None}
    )
    refusals: list[str] = []
    if row.get("element_id") is None:
        refusals.append("standard name does not exist")
    if row.get("name_stage") != "accepted":
        refusals.append("standard name is not accepted")
    if row.get("docs_stage") != "accepted":
        refusals.append("documentation is not accepted")
    if row.get("has_claimed_at") or row.get("has_claim_token"):
        refusals.append("standard name has an active claim")
    if not isinstance(documentation, str):
        refusals.append("documentation is unavailable")
    if row.get("transformation_type") != expected_before:
        refusals.append(
            "stored transformation type does not match expected before-state"
        )
    if row.get("cocos") != 17:
        refusals.append("scalar COCOS authority is not exactly 17")
    if len(edges) != 1 or edges[0].get("cocos_id") != 17:
        refusals.append("HAS_COCOS authority is not exactly one edge to COCOS 17")
    if not children:
        refusals.append("structural child closure is empty")
    if child_classes != [expected_after]:
        refusals.append(
            "eligible structural children do not resolve uniquely to expected after-state"
        )
    manifest = {
        "schema": COCOS_TRANSFORMATION_REPAIR_MANIFEST_SCHEMA,
        "operation": "repair_structural_cocos_transformation_metadata",
        "reason": reason,
        "name_id": name_id,
        "element_id": row.get("element_id"),
        "origin": row.get("origin"),
        "name_stage": row.get("name_stage"),
        "docs_stage": row.get("docs_stage"),
        "has_claimed_at": bool(row.get("has_claimed_at")),
        "has_claim_token": bool(row.get("has_claim_token")),
        "documentation_sha256": (
            _sha256_text(documentation) if isinstance(documentation, str) else None
        ),
        "documentation_chars": (
            len(documentation) if isinstance(documentation, str) else None
        ),
        "transformation_type_before": row.get("transformation_type"),
        "transformation_type_after": expected_after,
        "cocos": row.get("cocos"),
        "cocos_edges": edges,
        "children": children,
        "eligible_child_ids": sorted(str(child["id"]) for child in eligible),
        "eligible_child_classes": child_classes,
        "refusals": refusals,
    }
    return manifest


@retry_on_deadlock()
def repair_structural_cocos_transformation_metadata(
    name_id: str,
    *,
    expected_before: str,
    expected_after: str,
    reason: str,
    apply: bool = False,
    manifest_sha256: str | None = None,
    run_id: str | None = None,
    gc: Any | None = None,
) -> dict[str, Any]:
    """Preview or apply one signed structural COCOS metadata correction.

    The manifest binds the accepted documentation bytes, target graph identity,
    COCOS edge, and complete direct-child closure. Apply locks that closure,
    re-derives the same manifest, and changes only the transformation scalar.
    """
    from iter_codex.graph.client import GraphClient  # noqa: PLC0415
    from iter_codex.standard_names.graph_store.graph_foundation import _TransactionQuery
    from iter_codex.standard_names.graph_store.graph_review_persistence import (
        _authority_payload_hash,
    )

    if not name_id.strip():
        raise ValueError("COCOS transformation repair requires a target identity")
    if not expected_before.strip() or not expected_after.strip():
        raise ValueError("COCOS transformation repair requires both metadata states")
    if expected_before == expected_after:
        raise ValueError(
            "COCOS transformation repair requires a changed metadata state"
        )
    if not reason.strip():
        raise ValueError("COCOS transformation repair requires a non-empty reason")
    if apply and manifest_sha256 is None:
        raise ValueError("apply requires manifest_sha256")
    if manifest_sha256 is not None and not _LOWERCASE_SHA256_RE.fullmatch(
        manifest_sha256
    ):
        raise ValueError("manifest_sha256 must be a lowercase SHA-256 digest")

    event_id = (
        f"sn-change:cocos-transformation-metadata-repair:{manifest_sha256}"
        if manifest_sha256
        else None
    )
    owns = gc is None
    client: Any = GraphClient() if owns else gc
    try:
        with client.session() as session:
            transaction = session.begin_transaction()
            query_handle = _TransactionQuery(transaction)
            try:
                if apply:
                    replay_rows = query_handle.query(
                        """
                        // COCOS transformation metadata repair replay
                        OPTIONAL MATCH (change:StandardNameChange {id: $event_id})
                        RETURN change.to_name AS postconditions_json
                        """,
                        event_id=event_id,
                    )
                    postconditions_json = (
                        replay_rows[0].get("postconditions_json")
                        if replay_rows
                        else None
                    )
                    if postconditions_json is not None:
                        recorded = json.loads(postconditions_json)
                        current = query_handle.query(
                            """
                            // COCOS transformation metadata repair replay postconditions
                            MATCH (sn:StandardName {id: $name_id})
                            RETURN sn.cocos_transformation_type AS transformation_type,
                                   sn.cocos AS cocos,
                                   sn.documentation AS documentation,
                                   [(sn)-[edge:HAS_COCOS]->(convention:COCOS) | {
                                     element_id: elementId(edge),
                                     cocos_id: convention.id
                                   }] AS cocos_edges
                            """,
                            name_id=name_id,
                        )
                        if len(current) != 1 or any(
                            (
                                current[0].get(key) != value
                                if key != "documentation_sha256"
                                else _sha256_text(current[0]["documentation"]) != value
                            )
                            for key, value in recorded.items()
                        ):
                            raise SignConventionRepairConflict(
                                "recorded COCOS transformation repair lost its postcondition"
                            )
                        transaction.rollback()
                        return {
                            "schema": COCOS_TRANSFORMATION_REPAIR_RECEIPT_SCHEMA,
                            "outcome": "already_applied",
                            "changed": 0,
                            "manifest_sha256": manifest_sha256,
                            "model_spend_usd": 0.0,
                        }

                manifest = _cocos_transformation_repair_authority(
                    query_handle,
                    name_id,
                    expected_before,
                    expected_after,
                    reason,
                )
                computed_hash = _authority_payload_hash(manifest)
                if apply and computed_hash != manifest_sha256:
                    raise SignConventionRepairConflict(
                        "fresh COCOS transformation manifest does not match signed hash"
                    )
                if manifest["refusals"]:
                    transaction.rollback()
                    return {
                        "schema": COCOS_TRANSFORMATION_REPAIR_RECEIPT_SCHEMA,
                        "outcome": "refused",
                        "changed": 0,
                        "refusals": manifest["refusals"],
                        "manifest": manifest,
                        "manifest_sha256": computed_hash,
                        "model_spend_usd": 0.0,
                    }
                if not apply:
                    transaction.rollback()
                    return {
                        "schema": COCOS_TRANSFORMATION_REPAIR_RECEIPT_SCHEMA,
                        "outcome": "would_apply",
                        "changed": 0,
                        "would_change": 1,
                        "refusals": [],
                        "manifest": manifest,
                        "manifest_sha256": computed_hash,
                        "model_spend_usd": 0.0,
                    }

                element_ids = [manifest["element_id"]] + [
                    child["element_id"] for child in manifest["children"]
                ]
                locked = query_handle.query(
                    """
                    // COCOS transformation metadata repair lock
                    UNWIND $element_ids AS expected
                    MATCH (node) WHERE elementId(node) = expected
                    SET node.id = node.id
                    RETURN collect(elementId(node)) AS element_ids
                    """,
                    element_ids=element_ids,
                )
                if sorted(locked[0].get("element_ids") or []) != sorted(element_ids):
                    raise SignConventionRepairConflict(
                        "COCOS transformation authority changed while locking"
                    )
                locked_manifest = _cocos_transformation_repair_authority(
                    query_handle,
                    name_id,
                    expected_before,
                    expected_after,
                    reason,
                )
                if (
                    locked_manifest["refusals"]
                    or _authority_payload_hash(locked_manifest) != computed_hash
                ):
                    raise SignConventionRepairConflict(
                        "COCOS transformation authority changed while acquiring locks"
                    )

                updated = query_handle.query(
                    """
                    // COCOS transformation metadata compare-and-set
                    MATCH (sn:StandardName {id: $name_id})
                    WHERE elementId(sn) = $element_id
                      AND sn.name_stage = 'accepted'
                      AND sn.docs_stage = 'accepted'
                      AND sn.claimed_at IS NULL
                      AND sn.claim_token IS NULL
                      AND sn.documentation = $documentation
                      AND sn.cocos_transformation_type = $expected_before
                      AND sn.cocos = 17
                    MATCH (sn)-[edge:HAS_COCOS]->(:COCOS {id: 17})
                    WHERE elementId(edge) = $edge_element_id
                    SET sn.updated_at = datetime(),
                        sn.cocos_transformation_type = $expected_after
                    RETURN sn.id AS id
                    """,
                    name_id=name_id,
                    element_id=manifest["element_id"],
                    documentation=query_handle.query(
                        """
                        MATCH (sn:StandardName {id: $name_id})
                        RETURN sn.documentation AS documentation
                        """,
                        name_id=name_id,
                    )[0]["documentation"],
                    expected_before=expected_before,
                    expected_after=expected_after,
                    edge_element_id=manifest["cocos_edges"][0]["element_id"],
                )
                if updated != [{"id": name_id}]:
                    raise SignConventionRepairConflict(
                        "COCOS transformation metadata compare-and-set changed"
                    )
                current = query_handle.query(
                    """
                    // COCOS transformation metadata repair postconditions
                    MATCH (sn:StandardName {id: $name_id})
                    RETURN sn.cocos_transformation_type AS transformation_type,
                           sn.cocos AS cocos,
                           sn.documentation AS documentation,
                           [(sn)-[edge:HAS_COCOS]->(convention:COCOS) | {
                             element_id: elementId(edge),
                             cocos_id: convention.id
                           }] AS cocos_edges
                    """,
                    name_id=name_id,
                )
                postconditions = {
                    "transformation_type": expected_after,
                    "cocos": 17,
                    "documentation_sha256": manifest["documentation_sha256"],
                    "cocos_edges": manifest["cocos_edges"],
                }
                if len(current) != 1 or any(
                    (
                        current[0].get(key) != value
                        if key != "documentation_sha256"
                        else _sha256_text(current[0]["documentation"]) != value
                    )
                    for key, value in postconditions.items()
                ):
                    raise SignConventionRepairConflict(
                        "COCOS transformation metadata repair postconditions failed"
                    )
                change_rows = query_handle.query(
                    """
                    // COCOS transformation metadata repair durable receipt
                    CREATE (change:StandardNameChange {
                      id: $event_id,
                      from_name: $expected_before,
                      to_name: $postconditions_json,
                      operation: 'repair_structural_cocos_transformation_metadata',
                      reason: $reason,
                      origin: 'deterministic_metadata_audit',
                      run_id: $run_id,
                      changed_at: datetime(),
                      internal: true,
                      manifest_sha256: $manifest_sha256})
                    WITH change
                    MATCH (sn:StandardName {id: $name_id})
                    MERGE (sn)-[:HAS_INTERNAL_CHANGE]->(change)
                    RETURN change.id AS change_id
                    """,
                    event_id=(
                        "sn-change:cocos-transformation-metadata-repair:"
                        f"{computed_hash}"
                    ),
                    expected_before=expected_before,
                    postconditions_json=json.dumps(
                        postconditions, sort_keys=True, separators=(",", ":")
                    ),
                    reason=reason,
                    run_id=run_id,
                    manifest_sha256=computed_hash,
                    name_id=name_id,
                )
                if len(change_rows) != 1:
                    raise SignConventionRepairConflict(
                        "COCOS transformation repair receipt was not written exactly once"
                    )
                transaction.commit()
                return {
                    "schema": COCOS_TRANSFORMATION_REPAIR_RECEIPT_SCHEMA,
                    "outcome": "applied",
                    "changed": 1,
                    "manifest": manifest,
                    "manifest_sha256": computed_hash,
                    "change_id": change_rows[0]["change_id"],
                    "documentation_changed": False,
                    "model_spend_usd": 0.0,
                }
            except BaseException:
                if not transaction.closed:
                    transaction.rollback()
                raise
    finally:
        if owns:
            client.close()


def unit_spelling_census(names: list[dict[str, Any]]) -> dict[str, Any]:
    """Count every quantity carried in more than one unit spelling.

    Each entry of *names* supplies ``id`` (or ``name``), ``unit``, an optional
    ``description`` and an optional physics domain. Names are grouped by the
    quantity they state, as ``unit_audit.quantity_of_name`` reads it, and within
    a quantity by the unit spelling they carry.

    A quantity is a duplicate when its names carry more than one spelling and
    every pair of them is dimensionally equal. It is resolved when the spelling
    record names the canonical unit that the duplicates are rewritten to, and
    unresolved otherwise. A quantity whose spellings are not all dimensionally
    equal is reported under ``divergences``: a recorded exception stands with its
    reason, and an unrecorded divergence is a defect.

    Names whose unit does not fit the dimension their quantity has are listed
    under ``dimension_mismatches``. A clean quantity contributes nothing to
    either list, so a census over clean names reports no duplicates, no
    divergences and no mismatches.
    """
    from iter_codex.standard_names.unit_audit import unit_dimension
    from iter_codex.standard_names.unit_overrides import (
        quantity_spelling,
        spelling_exception,
    )

    grouped: dict[str, dict[str, list[str]]] = {}
    unit_missing: list[str] = []
    dimension_mismatches: list[dict[str, str]] = []
    for row in names:
        name = str(row.get("id") or row.get("name") or "").strip()
        unit = str(row.get("unit") or "").strip()
        if not name:
            continue
        if not unit:
            unit_missing.append(name)
            continue
        quantity = quantity_of_name(name)
        grouped.setdefault(quantity, {}).setdefault(unit, []).append(name)
        issues = name_unit_consistency_check({"id": name, "unit": unit})
        if issues:
            dimension_mismatches.append(
                {
                    "name": name,
                    "unit": unit,
                    "quantity": quantity,
                    "domain": str(row.get("physics_domain") or row.get("domain") or ""),
                    "issues": issues,
                }
            )

    duplicates: list[dict[str, Any]] = []
    divergences: list[dict[str, Any]] = []
    for quantity in sorted(grouped):
        spellings = grouped[quantity]
        units = sorted(spellings)
        if len(units) < 2:
            continue
        by_dimension: dict[str, list[str]] = {}
        for unit in units:
            dimension = unit_dimension(unit)
            by_dimension.setdefault(
                "__unparsed__" if dimension is None else dimension, []
            ).append(unit)
        equal_clusters = [
            cluster for cluster in by_dimension.values() if len(cluster) > 1
        ]
        canonical = quantity_spelling(quantity)
        exception = spelling_exception(quantity)
        for cluster in equal_clusters:
            if exception is not None and set(cluster) <= set(exception.spellings):
                # The record states these spellings carry different meaning, so
                # a dimensionally equal pair here is a recorded exception rather
                # than two spellings of one quantity.
                divergences.append(
                    {
                        "quantity": quantity,
                        "spellings": [
                            {"unit": unit, "names": sorted(spellings[unit])}
                            for unit in cluster
                        ],
                        "name_count": sum(len(spellings[unit]) for unit in cluster),
                        "recorded_exception": True,
                        "reason": exception.reason,
                    }
                )
                continue
            duplicates.append(
                {
                    "quantity": quantity,
                    "spellings": [
                        {"unit": unit, "names": sorted(spellings[unit])}
                        for unit in cluster
                    ],
                    "name_count": sum(len(spellings[unit]) for unit in cluster),
                    "equal_dimension": True,
                    "resolved": canonical is not None,
                    "canonical": canonical,
                }
            )
        if len(by_dimension) < 2:
            continue
        entry = {
            "quantity": quantity,
            "spellings": [
                {"unit": unit, "names": sorted(spellings[unit])} for unit in units
            ],
            "name_count": sum(len(names) for names in spellings.values()),
            "recorded_exception": exception is not None,
            "reason": exception.reason if exception is not None else None,
        }
        divergences.append(entry)

    return {
        "name_count": sum(
            len(names) for spellings in grouped.values() for names in spellings.values()
        ),
        "quantity_count": len(grouped),
        "duplicate_quantities": duplicates,
        "divergences": divergences,
        "unresolved_duplicate_count": sum(
            1 for entry in duplicates if not entry["resolved"]
        ),
        "unrecorded_divergence_count": sum(
            1 for entry in divergences if not entry["recorded_exception"]
        ),
        "dimension_mismatches": sorted(
            dimension_mismatches, key=lambda row: (row["quantity"], row["name"])
        ),
        "unit_missing": sorted(unit_missing),
        "clean": not duplicates
        and not divergences
        and not dimension_mismatches
        and not unit_missing,
    }


LIVE_NAME_CENSUS_QUERY = """
MATCH (sn:StandardName)
WHERE coalesce(sn.name_stage, '') <> 'superseded'
OPTIONAL MATCH (sn)-[:HAS_UNIT]->(u:Unit)
RETURN sn.id AS id,
       coalesce(u.id, sn.unit) AS unit,
       sn.description AS description,
       sn.physics_domain AS physics_domain,
       sn.kind AS kind
ORDER BY sn.id
"""


def live_unit_spelling_census(graph: Any) -> dict[str, Any]:
    """Read every live standard name from *graph* and census its spellings.

    The committed census artifact is reproducible from this function alone, so
    a later reader regenerates it from the revision it was taken at instead of
    trusting the numbers in the artifact.
    """
    rows = [dict(row) for row in graph.query(LIVE_NAME_CENSUS_QUERY)]
    census = unit_spelling_census(rows)
    census["source"] = "live graph: StandardName nodes with name_stage != superseded"
    census["names_scanned"] = len(rows)
    return census


# ---------------------------------------------------------------------------
# Naming-rule reads (NR-1..NR-7)
#
# The seven adopted naming rules (sn_composition_rules.yaml) are read against a
# name here, in the same audit family the generation pipeline runs, so the same
# instrument both audits a candidate and measures the live catalog. Each rule is
# a narrow detector that fires only when the definition states the fact the name
# is missing: the evidence a reader needs is the definition's own words, quoted
# back. A name gets one of three results — it conforms, it breaks a named rule,
# or it raises an edge case the rules do not settle, which is listed for the
# lead and never decided here.
# ---------------------------------------------------------------------------

NAMING_RULES: tuple[str, ...] = tuple(f"NR-{n}" for n in range(1, 8))

RESULT_CONFORMS = "conforms"
RESULT_BREAKS = "breaks_a_rule"
RESULT_EDGE = "edge_case"

RULE_TITLES: dict[str, str] = {
    "NR-1": "Identity — a word that changes the number belongs in the name",
    "NR-2": "Specification — where and how a quantity is evaluated belongs in the definition",
    "NR-3": "Owner — a locus names its owner unless the term is unique",
    "NR-4": "Parent — a generic parent name names the general quantity",
    "NR-5": "Settled terms — a settled term is used only with that meaning",
    "NR-6": "Transfer — a transfer names both donor and recipient",
    "NR-7": "One name — one quantity has one name",
}

#: Nouns that name the physical quantity a rate or time belongs to. A rate or a
#: time whose definition names one of these, while the name does not, is the
#: identity defect NR-1 describes ("the quantity a rate or time belongs to").
_RATE_TIME_QUANTITIES = (
    "current",
    "density",
    "temperature",
    "energy",
    "power",
    "flux",
    "pressure",
    "velocity",
    "momentum",
    "photon",
    "photoelectron",
    "neutron",
    "electron",
    "ion",
    "mass",
    "charge",
    "voltage",
    "field",
)

#: Species tokens that name an element whose bare form also counts neutrals.
#: The set is the element vocabulary the catalog actually names, so a bare
#: species read is not blind to an element it has never met.
_SPECIES_TOKENS = (
    "hydrogen",
    "deuterium",
    "tritium",
    "helium",
    "beryllium",
    "boron",
    "carbon",
    "nitrogen",
    "oxygen",
    "neon",
    "argon",
    "iron",
    "krypton",
    "lithium",
    "tungsten",
    "xenon",
)

#: Units that denote an energy flux rather than a number flux.
_ENERGY_FLUX_UNIT_RE = re.compile(r"W[./·*]?m\^?[-−]?2|W\.m-2|W/m\^?2")

#: Population quantities a species token can be the subject of. A bare species
#: named with one of these, and with neither an ion, neutral or atom qualifier,
#: is the species charge-class defect NR-1 records as ruled on 2026-11-30.
_SPECIES_QUANTITIES = (
    "density",
    "velocity",
    "temperature",
    "count",
    "rate",
    "flux",
    "pressure",
    "source",
    "energy",
    "power",
    "mass",
    "concentration",
)


_EQUIVALENT_ELECTRON_UNIT_RE = re.compile(
    r"(?:one|1)\s+(?:count\s+unit|equivalent[- ]electron|count)\s+per\s+"
    r"(?:\w+\s+){0,2}(?:atom|molecule|particle)"
    r"|contribut(?:es|ing)\s+(?:one|1)\s+equivalent"
    r"|corresponds\s+to\s+(?:one|1)\s+equivalent"
    r"|(?:atomic|nuclear)\s+(?:number|charge)\s+(?:number\s+)?(?:one|1)\b"
    r"|Z_\{?[A-Za-z]\}?\s*=\s*1\b",
    re.IGNORECASE,
)

_EQUIVALENT_ELECTRON_NEGATION_RE = re.compile(
    r"rather than (?:as )?(?:an? )?equivalent[- ]electron"
    r"|instead of (?:as )?(?:an? )?equivalent[- ]electron"
    r"|not (?:as )?(?:an? )?equivalent[- ]electron",
    re.IGNORECASE,
)


#: Species whose nuclei each carry one electron, so that an equivalent-electron
#: accounting of that species changes no number.
_ONE_ELECTRON_SPECIES = ("hydrogen", "deuterium", "tritium")


def _equivalent_electron_is_particle_count(joined: str, name: str = "") -> bool:
    """Whether an equivalent-electron accounting changes no number.

    One equivalent electron per particle is the particle count itself, so a
    name that states the particle count already states the quantity. A
    definition that denies an equivalent-electron reading makes no claim the
    name must carry. A species with a different electron content does change
    the number, and its name keeps the finding.

    A name for one species whose nuclei each carry a single electron states the
    particle count and the equivalent-electron count with the one number the
    physics fixes, so the convention's word is not required in the name even
    where the definition states it and a sibling carries it.
    """
    if _EQUIVALENT_ELECTRON_NEGATION_RE.search(joined) or (
        _EQUIVALENT_ELECTRON_UNIT_RE.search(joined)
    ):
        return True
    name_tokens = set(_name_tokens(name)) if name else set()
    species = [token for token in _ONE_ELECTRON_SPECIES if token in name_tokens]
    return len(species) == 1 and not any(
        other in name_tokens and other not in species for other in _SPECIES_TOKENS
    )


def _species_quantity_findings(
    name: str, tokens: list[str], joined: str
) -> list[NamingRuleFinding]:
    """NR-1: a name for one species states whether it counts ions or neutrals.

    A bare element that is the subject of a population quantity, with no ion,
    neutral or atom qualifier, breaks the identity rule. A bare species means
    every particle of that species, so a name whose definition counts all of
    them keeps the bare species; every member of a ratio states its class. An
    equivalent-electron accounting names electrons rather than the species
    particles, and a device's material (`iron_core_segment`) is not a plasma
    species, so neither is read. A pair of species is not one species and is
    listed rather than decided.
    """
    species_found = [species for species in _SPECIES_TOKENS if species in tokens]
    if (
        not species_found
        or "equivalent_electron" in name
        or "iron_core_segment" in name
    ):
        return []

    # A pair of species is listed rather than decided unless the record says
    # which particles it counts. The fuel-mix ruling decides that case for a
    # deuterium-tritium density: a record whose definition names ions breaks
    # the bare pair, and one that states no class stays open.
    pair = any(
        left in species_found and right in species_found
        for left, right in zip(tokens, tokens[1:], strict=False)
    )
    if pair:
        # The pair ruling states the class in addition to the pair form, so a
        # pair whose name already states its class conforms.
        if any(qualifier in tokens for qualifier in ("ion", "neutral", "atom")):
            return []
        ion_phrase = re.search(
            r"[^.]*(?:deuterium|tritium|fuel)[^.]*\bions?\b[^.]*",
            joined,
            re.IGNORECASE,
        )
        if ion_phrase and any(
            quantity in tokens
            for quantity in ("density", "count", "flux", "concentration")
        ):
            return [_rule_finding("NR-1", tuple(species_found), ion_phrase.group(0))]
        return [
            _rule_finding(
                "NR-1",
                tuple(species_found),
                "the name carries a species pair; whether each species counts "
                "ions or neutrals is open",
                verdict=RESULT_EDGE,
            )
        ]

    # Every species in a ratio states its class, member by member. The `_to_`
    # connector counts only when it joins the pair, not in `due_to_<process>`.
    # A breeding ratio counts atoms produced against neutrons consumed, not
    # two plasma populations, so it states no charge class.
    if "breeding" in tokens:
        return []

    if "ratio" in tokens or re.search(r"(?<!due)_to_", name):
        findings = []
        for species in species_found:
            if re.search(
                rf"(?:^|_){re.escape(species)}_(?:ion|neutral|atom)(?:_|$)", name
            ):
                continue
            findings.append(
                _rule_finding(
                    "NR-1",
                    (species,),
                    f"the name gives {species} no charge class; every member of "
                    "a ratio states one",
                )
            )
        return findings

    if any(qualifier in tokens for qualifier in ("ion", "neutral", "atom")):
        return []

    # A count that takes every particle of the species keeps the bare species.
    if any(quantity in tokens for quantity in ("count", "rate", "flux")) and re.search(
        r"\bions? and neutrals?\b|\bevery particle\b|\ball particles\b"
        r"|\btotal nuclear charge\b|\bequivalent[- ]electrons?\b",
        joined,
        re.IGNORECASE,
    ):
        return []

    if not any(quantity in tokens for quantity in _SPECIES_QUANTITIES):
        return []

    species = species_found[0]
    ion_phrase = re.compile(
        rf"[^.]*(?:\b{species}\s+ions?\b|\b{species}-ion\b)[^.]*", re.IGNORECASE
    ).search(joined)
    evidence = (
        ion_phrase.group(0)
        if ion_phrase
        else f"the name counts {species} without stating ions or neutrals"
    )
    return [_rule_finding("NR-1", (species,), evidence)]


def _name_tokens(name: str) -> list[str]:
    return [token for token in str(name or "").lower().split("_") if token]


def _words(text: str) -> list[str]:
    """Lower-case words of prose, where a hyphen joined a compound in a name."""
    return re.findall(r"[a-z]+", str(text or "").lower())


def _contains_phrase(tokens: Sequence[str], phrase: str) -> bool:
    """Whether *phrase* appears in *tokens* as a contiguous run."""
    parts = phrase.split("_")
    width = len(parts)
    for index in range(len(tokens) - width + 1):
        if list(tokens[index : index + width]) == parts:
            return True
    return False


def _name_loci(tokens: Sequence[str]) -> tuple[str, ...]:
    """The registered locus phrases a name carries, longest first."""
    return _name_loci_cached(tuple(tokens))


@lru_cache(maxsize=65_536)
def _name_loci_cached(tokens: tuple[str, ...]) -> tuple[str, ...]:
    found = [locus for locus in _isn_locus_tokens() if _contains_phrase(tokens, locus)]
    return tuple(sorted(found, key=lambda locus: (-len(locus), locus)))


def _maximal_loci(loci: Sequence[str]) -> tuple[str, ...]:
    """The carried loci that are not part of a longer carried locus."""
    return tuple(
        locus
        for locus in loci
        if not any(
            other != locus and _contains_phrase(other.split("_"), locus)
            for other in loci
        )
    )


def _locus_is_stated(
    locus: str, defined_loci: Sequence[str], words: Sequence[str]
) -> bool:
    """Whether the definition states the locus by its head noun or as a phrase.

    A name's locus is stated when the definition names the locus's head noun
    ("inside_flux_surface" is stated by "a magnetic flux surface"), or when a
    locus the definition carries contains every word of the name's locus.
    """
    if locus.split("_")[-1] in words:
        return True
    locus_words = set(locus.split("_"))
    return any(locus_words <= set(defined.split("_")) for defined in defined_loci)


def _strip_loci(tokens: Sequence[str], loci: Sequence[str]) -> tuple[str, ...]:
    """The name's tokens with every carried locus phrase removed."""
    out = list(tokens)
    for locus in loci:
        parts = locus.split("_")
        width = len(parts)
        index = 0
        while index <= len(out) - width:
            if out[index : index + width] == parts:
                del out[index : index + width]
                continue
            index += 1
    return tuple(out)


def _population_bases(names: Sequence[str]) -> dict[tuple[str, ...], int]:
    """How many names in a population share each locus-stripped base."""
    counts: dict[tuple[str, ...], int] = {}
    for item in names:
        tokens = _name_tokens(item)
        base = _strip_loci(tokens, _name_loci(tokens))
        counts[base] = counts.get(base, 0) + 1
    return counts


def _first_sentence(text: str) -> str:
    """The definition's identity sentence: the text up to its first full stop."""
    text = " ".join(str(text or "").split())
    if not text:
        return ""
    match = re.search(r"(?<=[.!?])\s", text)
    return text[: match.start()] if match else text


def _rule_finding(
    rule: str,
    words: tuple[str, ...],
    evidence: str,
    *,
    verdict: str = RESULT_BREAKS,
    routes_to_grammar: bool = False,
) -> NamingRuleFinding:
    return NamingRuleFinding(
        rule=rule,
        verdict=verdict,
        words=tuple(words),
        evidence=" ".join(str(evidence).split())[:400],
        routes_to_grammar=routes_to_grammar,
    )


@dataclass(frozen=True)
class NamingRuleFinding:
    """One rule's finding against one name, with the words that show it."""

    rule: str
    verdict: str
    words: tuple[str, ...]
    evidence: str
    routes_to_grammar: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "rule": self.rule,
            "verdict": self.verdict,
            "words": list(self.words),
            "evidence": self.evidence,
            "routes_to_grammar": self.verdict == RESULT_BREAKS and self.rule == "NR-6",
        }


@dataclass(frozen=True)
class NameRuleRead:
    """One live name's result against the rules, with every rule that fired."""

    sn_id: str
    name_stage: str | None
    result: str
    findings: tuple[NamingRuleFinding, ...]
    rules_version: str
    unit: str | None = None
    source_count: int = 0
    child_count: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "result", self.result or RESULT_CONFORMS)

    @property
    def breaking_rules(self) -> tuple[str, ...]:
        return tuple(
            finding.rule
            for finding in self.findings
            if finding.verdict == RESULT_BREAKS
        )

    @property
    def edge_rules(self) -> tuple[str, ...]:
        return tuple(
            finding.rule for finding in self.findings if finding.verdict == RESULT_EDGE
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.sn_id,
            "name_stage": self.name_stage,
            "result": self.result,
            "rules_version": self.rules_version,
            "findings": [finding.as_dict() for finding in self.findings],
        }


@dataclass(frozen=True)
class RuleCheck:
    """One rule's population: the names that break it and the cases it leaves open."""

    key: str
    description: str
    breaking: tuple[str, ...]
    edge_cases: tuple[str, ...]

    @property
    def count(self) -> int:
        return len(self.breaking) + len(self.edge_cases)

    def as_dict(self) -> dict[str, Any]:
        return {
            "rule": self.key,
            "description": self.description,
            "breaking_count": len(self.breaking),
            "edge_case_count": len(self.edge_cases),
        }


@dataclass
class RulesReadResult:
    """Outcome of reading the live names against the seven rules at one version."""

    live_names: int
    rules_version: str
    states: tuple[NameRuleRead, ...]
    checks: dict[str, RuleCheck]

    def counts_by_result(self) -> dict[str, int]:
        counts = {RESULT_CONFORMS: 0, RESULT_BREAKS: 0, RESULT_EDGE: 0}
        for state in self.states:
            counts[state.result] = counts.get(state.result, 0) + 1
        return counts

    def counts_by_rule(self) -> dict[str, dict[str, int]]:
        return {
            key: {
                "breaking": len(check.breaking),
                "edge_case": len(check.edge_cases),
            }
            for key, check in self.checks.items()
        }

    @property
    def breaking(self) -> tuple[NameRuleRead, ...]:
        return tuple(state for state in self.states if state.result == RESULT_BREAKS)

    @property
    def edge_cases(self) -> tuple[NameRuleRead, ...]:
        return tuple(state for state in self.states if state.result == RESULT_EDGE)

    def state_for(self, sn_id: str) -> NameRuleRead | None:
        for state in self.states:
            if state.sn_id == sn_id:
                return state
        return None

    def as_dict(self) -> dict[str, Any]:
        """The compact report: counts and the names that did not conform.

        Conforming names are counted, never listed, so the committed report
        stays small; the full per-name read is written beside it.
        """
        return {
            "live_names": self.live_names,
            "rules_version": self.rules_version,
            "rules": list(NAMING_RULES),
            "counts_by_result": self.counts_by_result(),
            "counts_by_rule": self.counts_by_rule(),
            "breaks": [state.as_dict() for state in self.breaking],
            "edge_cases": [state.as_dict() for state in self.edge_cases],
        }


def _read_identity(
    name: str,
    tokens: list[str],
    sentence: str,
    source_sentences: list[str],
) -> list[NamingRuleFinding]:
    """NR-1: a word that changes the number the quantity takes must be in the name."""
    findings: list[NamingRuleFinding] = []
    joined = ". ".join([sentence, *source_sentences]).lower()
    degenerate_accounting = _equivalent_electron_is_particle_count(joined, name)

    # The definition says it is expressed as an equivalent-electron count while
    # the name carries no equivalent-electron accounting.
    if "equivalent-electron" in joined or "equivalent electron" in joined:
        if (
            "equivalent_electron" not in name
            and "equivalent" not in tokens
            and "electron_equivalent" not in name
            and not degenerate_accounting
        ):
            match = re.search(
                r"[^.]*equivalent[- ]electrons?[^.]*", joined, re.IGNORECASE
            )
            evidence = match.group(0) if match else joined
            findings.append(
                _rule_finding(
                    "NR-1",
                    ("equivalent_electron",),
                    evidence,
                )
            )

    # The source calls the measured temperature "apparent"; the name calls it
    # thermodynamic by omission.
    if "apparent" in joined and "temperature" in tokens and "apparent" not in tokens:
        match = re.search(r"[^.]*apparent[^.]*", joined, re.IGNORECASE)
        findings.append(
            _rule_finding("NR-1", ("apparent",), match.group(0) if match else joined)
        )

    # A bare element that is the subject of a population quantity: the species
    # charge-class ruling (2026-11-30) requires the name to state ions or
    # neutrals, whether or not the definition happens to say so.
    findings.extend(_species_quantity_findings(name, tokens, joined))

    # A rate or a time whose definition names the quantity it belongs to while
    # the name does not. The quantity must be the noun the rate or time belongs
    # to — "rate of <quantity>", "<quantity> ... decay time" — not any word that
    # happens to share the clause.
    if "rate" in tokens or "time" in tokens:
        for quantity in _RATE_TIME_QUANTITIES:
            if quantity in tokens:
                continue
            # The quantity word may exist only inside a degenerate
            # equivalent-electron accounting, which the name need not carry.
            if quantity == "electron" and degenerate_accounting:
                continue
            # An alignment qualifier states the field a rate belongs to, so a
            # parallel or toroidal rate names its field without the word.
            if quantity == "field" and any(
                alignment in tokens
                for alignment in (
                    "parallel",
                    "perpendicular",
                    "poloidal",
                    "toroidal",
                    "radial",
                    "vertical",
                )
            ):
                continue
            phrase = re.search(
                rf"\b{quantity}\s+(?:\w+\s+){{0,2}}rate\b"
                rf"|\b(?:decrease|decay|reduction)\b[^.]{{0,30}}\bof\b[^.]{{0,40}}\b{quantity}\b"
                rf"|\b{quantity}\b[^.]{{0,40}}\b(?:decay|relaxation|confinement|recovery)\s+time",
                joined,
                re.IGNORECASE,
            )
            if phrase:
                findings.append(
                    _rule_finding(
                        "NR-1",
                        (quantity,),
                        re.search(
                            rf"[^.]*\b{quantity}\b[^.]*", joined, re.IGNORECASE
                        ).group(0),
                    )
                )
                break

    return findings


def _read_specification(
    name: str,
    tokens: list[str],
    sentence: str,
    sibling_bases: Mapping[tuple[str, ...], int] | None,
) -> list[NamingRuleFinding]:
    """NR-2: an evaluation locus belongs in the definition unless a sibling needs it.

    An omitted locus leaves a documentation edge. An explicitly different
    locus contradicts the quantity the name identifies and is a rule break.
    """
    findings: list[NamingRuleFinding] = []
    name_loci = _maximal_loci(_name_loci(tokens))
    if not name_loci:
        return findings

    # The exception: the locus is kept only when a sibling name is identical
    # once its own loci are removed, so the two would otherwise read the same.
    # The population counts every name once, the read included, so more than
    # one name on the base is what makes a sibling.
    base = _strip_loci(tokens, name_loci)
    # Silence leaves a documentation gap; a stated alternative is evidence
    # that the definition and name identify different quantities.
    defined_loci = _name_loci(_words(sentence))
    if (
        not defined_loci
        and sibling_bases is not None
        and sibling_bases.get(base, 0) > 1
    ):
        return findings
    definition_words = set(_words(sentence))
    for locus in name_loci:
        if _locus_is_stated(locus, defined_loci, definition_words):
            continue
        findings.append(
            _rule_finding(
                "NR-2",
                (locus,),
                re.search(rf"[^.]*\b{locus}\b[^.]*", sentence, re.IGNORECASE)
                or sentence,
                verdict=RESULT_BREAKS if defined_loci else RESULT_EDGE,
            )
        )
    return findings


def _read_owner(
    name: str,
    tokens: list[str],
    sentence: str,
    unit: str | None,
) -> list[NamingRuleFinding]:
    """NR-3: a centre, centroid or axis names its owner unless the term is unique."""
    findings: list[NamingRuleFinding] = []
    # NR-3 gas-flow ruling (2026-11-30): a valve's flow rating names its owner,
    # or a flow states its cause (`_due_to_`). One that does neither breaks it.
    if "gas_flow" in name and "of_" not in name and "due_to_" not in name:
        findings.append(
            _rule_finding(
                "NR-3",
                ("gas_flow",),
                sentence or f"unit {unit}",
            )
        )
    # NR-3 midplane ruling (2026-11-30): a midplane coordinate names its
    # owning flux surface, so the name carries `_of_`.
    if re.search(r"_coordinate_at_.*midplane$", name) and "of_" not in name:
        findings.append(
            _rule_finding(
                "NR-3",
                tuple(token for token in tokens if token in {"midplane", "coordinate"}),
                sentence or name,
            )
        )
    return findings


def _read_parent(
    name: str,
    tokens: list[str],
    children: list[str],
) -> list[NamingRuleFinding]:
    """NR-4: a generic parent name names the general quantity its children specialise.

    A child specialises the parent by adding its own qualifier, so the test is
    that a child carries the parent's head quantity rather than every parent
    word: the rule states that neither the parent nor the child must acquire
    the other's qualifier.
    """
    if not children:
        return []
    connectors = {"due", "to", "of", "at", "in", "over", "from", "with"}
    head = next((token for token in reversed(tokens) if token not in connectors), "")
    if head and any(head in _name_tokens(child) for child in children):
        return []
    return [
        _rule_finding(
            "NR-4",
            tuple(tokens),
            f"no live child carries the parent's words; children: {', '.join(sorted(children)[:3])}",
        )
    ]


def _read_settled_terms(
    name: str,
    tokens: list[str],
    sentence: str,
    source_sentences: list[str],
    unit: str | None,
) -> list[NamingRuleFinding]:
    """NR-5: a settled term used only with its settled meaning, term by term."""
    findings: list[NamingRuleFinding] = []
    joined = ". ".join

    if "neutron_flux" in name and unit and _ENERGY_FLUX_UNIT_RE.search(unit):
        findings.append(
            _rule_finding(
                "NR-5",
                ("neutron_flux",),
                f"unit {unit} is an energy flux; a neutron flux counts neutrons",
            )
        )

    if "parity" in tokens:
        text = joined([sentence, *source_sentences]).lower()
        if re.search(r"\bsign\b", text) and not re.search(
            r"\b(?:symmetry|even|odd)\b", text
        ):
            findings.append(
                _rule_finding(
                    "NR-5",
                    ("parity",),
                    re.search(r"[^.]*\bsign\b[^.]*", text).group(0),
                )
            )

    if "radius" in tokens and "curvature" not in tokens:
        if re.search(
            r"curvature radius|radius of curvature|arc-of-circle|arc of (?:a )?circle"
            r"|circle radius of a single circular segment",
            sentence,
            re.IGNORECASE,
        ):
            findings.append(
                _rule_finding(
                    "NR-5",
                    ("radius",),
                    re.search(r"[^.]*curvature[^.]*", sentence, re.IGNORECASE)
                    or sentence,
                )
            )

    if "tilt_angle" in name and "incident" not in tokens:
        if re.search(r"incident angle", sentence, re.IGNORECASE):
            findings.append(
                _rule_finding(
                    "NR-5",
                    ("tilt_angle",),
                    re.search(r"[^.]*incident angle[^.]*", sentence, re.IGNORECASE)
                    or sentence,
                )
            )

    if "weight" in tokens and (unit or "").strip() == "1":
        text = joined([sentence, *source_sentences])
        # A relative weight in an objective function is a dimensionless
        # factor, which is what a unit of 1 states; the settled break is a
        # mass named as a weight.
        if re.search(r"\bmass\b", text, re.IGNORECASE) and not re.search(
            r"\bfactor\b|\brelative\b|\bcontribution\b|\bimportance\b",
            text,
            re.IGNORECASE,
        ):
            findings.append(
                _rule_finding(
                    "NR-5",
                    ("weight",),
                    re.search(r"[^.]*\bmass\b[^.]*", text, re.IGNORECASE) or sentence,
                )
            )

    if "flux_surface_normal" in name and "control_surface" in name:
        findings.append(
            _rule_finding(
                "NR-5",
                ("flux_surface_normal",),
                sentence or "the normal is to the control surface",
            )
        )

    if "minor_length" in name:
        text = ". ".join([sentence, *source_sentences])
        # NR-5 minor-length ruling (2026-11-30): `minor` is reserved for the
        # minor radius. A name whose definition is a side of an oblique
        # cross-section breaks it; any other name is re-read and listed.
        if re.search(
            r"oblique|parallelogram|beta[- ]side|inclined at angle",
            text,
        ):
            findings.append(
                _rule_finding(
                    "NR-5",
                    ("minor_length",),
                    sentence or text,
                )
            )
        else:
            findings.append(
                _rule_finding(
                    "NR-5",
                    ("minor_length",),
                    sentence or "no settled term for one side of a parallelogram",
                    verdict=RESULT_EDGE,
                )
            )

    return findings


def _read_transfer(
    name: str,
    tokens: list[str],
    sentence: str,
) -> list[NamingRuleFinding]:
    """NR-6: a transfer between two populations names both donor and recipient."""
    transfer = re.search(
        r"\btransfer\b[^.]*\bfrom\b([^.]*?)\bto\b([^.]*)", sentence, re.IGNORECASE
    )
    if not transfer:
        return []
    donor = transfer.group(1)
    recipient = transfer.group(2)
    population_nouns = {
        "particle",
        "particles",
        "population",
        "populations",
        "species",
        "ion",
        "ions",
        "electron",
        "electrons",
    }
    donor_nouns = {word for word in _words(donor) if word in population_nouns}
    recipient_nouns = {word for word in _words(recipient) if word in population_nouns}
    if not donor_nouns or not recipient_nouns:
        return []
    # The name must carry the donor's own noun distinctly from the recipient's.
    missing = {noun for noun in donor_nouns if noun.rstrip("s") not in tokens}
    if not missing:
        return []
    return [
        _rule_finding(
            "NR-6",
            tuple(sorted(missing)),
            transfer.group(0),
        )
    ]


def _read_one_name(
    name: str,
    tokens: list[str],
    existing_names: set[str],
) -> list[NamingRuleFinding]:
    """NR-7: one quantity has one name; an accounting-word insertion marks a duplicate."""
    findings: list[NamingRuleFinding] = []
    for other in existing_names:
        if other == name:
            continue
        other_tokens = _name_tokens(other)
        # The shorter name is the longer one with `equivalent`/`electron`
        # dropped: the two name the same quantity, one without the accounting.
        if len(other_tokens) != len(tokens) + 2:
            continue
        if other_tokens not in (
            [*tokens[:i], "equivalent", "electron", *tokens[i:]]
            for i in range(len(tokens) + 1)
        ):
            continue
        if "equivalent" in tokens or "electron" in tokens:
            continue
        findings.append(
            _rule_finding(
                "NR-7",
                tuple(tokens),
                f"the same quantity is also named {other}",
            )
        )
        break
    return findings


def _rules_version() -> str:
    from iter_codex.llm.prompt_loader import composition_rules_version

    return composition_rules_version() or "unknown"


def read_name_against_rules(
    name: str,
    *,
    description: str = "",
    documentation: str = "",
    unit: str | None = None,
    source_descriptions: Sequence[str] | None = None,
    existing_names: Sequence[str] | None = None,
    children: Sequence[str] | None = None,
    name_stage: str | None = None,
    rules_version: str | None = None,
    sibling_bases: Mapping[tuple[str, ...], int] | None = None,
) -> NameRuleRead:
    """Read one name against every rule and give it its one of three results.

    ``existing_names`` is the population a duplicate is judged against and
    ``children`` the live children a parent is judged by; both default to none,
    which is the candidate-time read where neither is known. ``sibling_bases``
    is the population's names with their loci stripped, computed once by
    :func:`build_rules_read` so the specification read is not quadratic.
    """
    name = str(name or "").strip().lower()
    sentence = _first_sentence(description)
    source_sentences = [
        _first_sentence(text)
        for text in (source_descriptions or ())
        if str(text).strip()
    ]
    tokens = _name_tokens(name)
    existing = {str(item).strip().lower() for item in (existing_names or ())} - {""}
    kids = [str(item).strip().lower() for item in (children or ()) if str(item).strip()]
    if sibling_bases is None:
        sibling_bases = _population_bases({name, *existing})

    findings: list[NamingRuleFinding] = []
    findings.extend(_read_identity(name, tokens, sentence, source_sentences))
    findings.extend(_read_specification(name, tokens, sentence, sibling_bases))
    findings.extend(_read_owner(name, tokens, sentence, unit))
    findings.extend(_read_parent(name, tokens, kids))
    findings.extend(_read_settled_terms(name, tokens, sentence, source_sentences, unit))
    findings.extend(_read_transfer(name, tokens, sentence))
    findings.extend(_read_one_name(name, tokens, existing))

    if any(finding.verdict == RESULT_BREAKS for finding in findings):
        result = RESULT_BREAKS
    elif findings:
        result = RESULT_EDGE
    else:
        result = RESULT_CONFORMS

    return NameRuleRead(
        sn_id=name,
        name_stage=name_stage,
        result=result,
        findings=tuple(findings),
        rules_version=rules_version or _rules_version(),
        unit=unit,
        source_count=len(source_sentences),
        child_count=len(kids),
    )


def naming_rule_check(
    candidate: dict[str, Any],
    existing_names: Sequence[str] | None = None,
) -> list[str]:
    """Run the seven naming-rule reads on a candidate, tagged for ``run_audits``.

    The candidate's description, unit, source descriptions and children are read
    where present; the duplicate check is the one rule that needs the wider
    population, so it runs only when the caller names one.
    """
    read = read_name_against_rules(
        str(candidate.get("id") or candidate.get("name") or ""),
        description=str(candidate.get("description") or ""),
        documentation=str(candidate.get("documentation") or ""),
        unit=candidate.get("unit"),
        source_descriptions=candidate.get("source_descriptions") or (),
        existing_names=existing_names or (),
        children=candidate.get("child_ids") or (),
    )
    issues: list[str] = []
    for finding in read.findings:
        issues.append(
            f"audit:{finding.rule}: name '{read.sn_id}' {finding.verdict} "
            f"[{', '.join(finding.words)}]: {finding.evidence}"
        )
    return issues


def build_rules_read(
    rows: Sequence[dict[str, Any]], rules_version: str | None = None
) -> RulesReadResult:
    """Read every row (one live name each) against the rules at one version."""
    version = rules_version or _rules_version()
    existing = {str(row.get("sn_id") or "") for row in rows if row.get("sn_id")}
    sibling_bases = _population_bases(sorted(existing))
    states: list[NameRuleRead] = []
    for row in sorted(rows, key=lambda item: str(item.get("sn_id") or "")):
        states.append(
            read_name_against_rules(
                str(row.get("sn_id") or ""),
                description=str(row.get("description") or ""),
                documentation=str(row.get("documentation") or ""),
                unit=row.get("unit"),
                source_descriptions=row.get("source_descriptions") or (),
                existing_names=existing,
                children=row.get("child_ids") or (),
                name_stage=row.get("name_stage"),
                rules_version=version,
                sibling_bases=sibling_bases,
            )
        )

    checks: dict[str, RuleCheck] = {}
    for rule in NAMING_RULES:
        breaking = tuple(
            state.sn_id
            for state in states
            if any(
                finding.rule == rule and finding.verdict == RESULT_BREAKS
                for finding in state.findings
            )
        )
        edges = tuple(
            state.sn_id
            for state in states
            if any(
                finding.rule == rule and finding.verdict == RESULT_EDGE
                for finding in state.findings
            )
        )
        checks[rule] = RuleCheck(
            key=rule,
            description=RULE_TITLES[rule],
            breaking=breaking,
            edge_cases=edges,
        )
    return RulesReadResult(
        live_names=len(states),
        rules_version=version,
        states=tuple(states),
        checks=checks,
    )


_LIVE_NAMES_FOR_RULES_QUERY = """
MATCH (sn:StandardName)
WHERE sn.name_stage IN $live
OPTIONAL MATCH (sn)-[:HAS_UNIT]->(u:Unit)
CALL (sn) {
  OPTIONAL MATCH (src:StandardNameSource)-[:PRODUCED_NAME]->(sn)
  OPTIONAL MATCH (src)-[:FROM_DD_PATH]->(dd:IMASNode)
  RETURN collect(DISTINCT dd.documentation) AS docs
}
CALL (sn) {
  OPTIONAL MATCH (child:StandardName)-[:HAS_PARENT]->(sn)
  WHERE child.name_stage IN $live
  RETURN collect(DISTINCT child.id) AS child_ids
}
RETURN sn.id AS sn_id,
       sn.name_stage AS name_stage,
       sn.description AS description,
       sn.documentation AS documentation,
       coalesce(u.id, sn.unit) AS unit,
       sn.physics_domain AS physics_domain,
       [doc IN docs WHERE doc IS NOT NULL AND doc <> ''] AS source_descriptions,
       child_ids
ORDER BY sn_id
"""


def live_name_rows(
    gc: Any | None = None, stages: Iterable[str] | None = None
) -> list[dict]:
    """Every live standard name as the rules and adopted readers read it.

    ``stages`` widens the inventory past the live stages. A reading that must
    report a name at its filed spelling after a rename has superseded it asks
    for the superseded stage, because the record still carries the definition
    the name was judged on.
    """
    from iter_codex.standard_names.domain_audit import LIVE_NAME_STAGES

    own = gc is None
    if own:
        from iter_codex.graph.client import GraphClient

        client: Any = GraphClient()
    else:
        client = gc
    try:
        return [
            dict(row)
            for row in client.query(
                _LIVE_NAMES_FOR_RULES_QUERY, live=sorted(stages or LIVE_NAME_STAGES)
            )
        ]
    finally:
        if own:
            client.close()


def read_live_names_against_rules(gc: Any | None = None) -> RulesReadResult:
    """Read every live standard name against the rules. Read-only, no graph write."""
    return build_rules_read(live_name_rows(gc))
