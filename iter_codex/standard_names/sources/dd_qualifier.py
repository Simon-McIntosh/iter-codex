"""DD source qualifier: determines which DD paths should receive standard names.

Structural Python predicates only — no YAML deny lists, no glob patterns.
Each check identifies a class of DD path that is structurally un-nameable
(string data, error fields, coordinate axes, etc.). All semantic quality
judgments (geometry specificity, engineering vs physics) are delegated to
the LLM at compose time via the skip mechanism in the compose prompt.

Design principle: checks must be justifiable from the *nature* of the data,
not from historical LLM scoring. If the LLM generates bad names for a path,
the fix is better prompting or review — not denying the source.

One class is settled rather than skipped: a time base is the coordinate its
sibling data are sampled on, so it is bound to the one shared time name and
never composed. A time quantity — an event time, a duration, a characteristic
time — is a quantity and is delegated to the composer like any other.
"""

from __future__ import annotations

import re

from iter_codex.core.node_categories import SN_SOURCE_CATEGORIES
from iter_codex.standard_names.sources.base import (
    ELIGIBLE,
    Qualification,
    SourceCandidate,
    assign,
    not_physical,
    skip,
)

#: The one standard name every time base realizes. A time base is a coordinate,
#: not a distinct physical quantity, so the catalog states it once and binds
#: every time axis to that identity.
SHARED_TIME_BASE_NAME = "time"

# Suffixes indicating error companion fields.
_ERROR_SUFFIXES: tuple[str, ...] = ("_error_upper", "_error_lower", "_error_index")

# Pattern matching placeholder / generic-container leaf names.
_PLACEHOLDER_RE = re.compile(
    r"^constant_(float|integer|boolean|string)_value$"
    r"|^generic_(float|integer)$"
)

# Documentation phrases that name a physical time rather than a time axis:
# an event time ("time of the thermal quench"), a duration, an elapsed time.
_TIME_QUANTITY_PHRASES: tuple[str, ...] = (
    "time of",
    "time at which",
    "time when",
    "time from",
    "time between",
    "time since",
    "time after",
    "time before",
    "time until",
    "duration",
    "elapsed time",
    "time taken",
    "time elapsed",
    "time interval",
    "time difference",
    "confinement time",
    "quench time",
    "decay time",
    "transit time",
    "sweep time",
    "response time",
    "lifetime",
    "life time",
    "burn time",
    "ramp time",
    "rise time",
    "fall time",
)

# Words that say the record describes a sampling coordinate rather than a
# measurement. A duration word inside such a sentence still describes an axis:
# "time base over the discharge duration" is the base, not the duration.
_TIME_AXIS_MARKERS: frozenset[str] = frozenset(
    {
        "base",
        "timebase",
        "axis",
        "coordinate",
        "coordinates",
        "grid",
        "index",
        "indices",
        "array",
        "vector",
        "sample",
        "samples",
        "sampled",
        "sampling",
        "timestamp",
        "timestamps",
        "stamp",
        "stamps",
        "window",
    }
)

# Documentation phrases that name a set of instants — an array of times, a
# time vector, a sampling base, a set of stamps. A record that names the set
# it is describes a coordinate; a record that names only an instant or a
# length does not, whatever order the two leaves' names suggest.
_TIME_SET_PHRASES: tuple[str, ...] = (
    "time array",
    "array of time",
    "time vector",
    "vector of time",
    "time base",
    "timebase",
    "time axis",
    "time coordinate",
    "time grid",
    "sampling time",
    "set of time",
)

# Phrases naming instants selected from another record's time array: the
# record reports where its data were taken, it does not order them.
_TIME_BORROWED_SET_PHRASES: tuple[str, ...] = (
    "time slice used from",
    "time slices used from",
)

_TIME_QUANTITY_RE = re.compile(
    r"\b(?:"
    + "|".join(phrase.replace(" ", r"\s+") for phrase in _TIME_QUANTITY_PHRASES)
    + r")\b"
)
_WORD_RE = re.compile(r"[a-z][a-z0-9]*")


# GGD grid-topology leaves that state a geometric quantity rather than
# structural metadata: the object coordinates and the object measure.
_GGD_PHYSICAL_LEAVES: tuple[str, ...] = (
    "geometry",
    "geometry_2d",
    "measure",
)

# Documentation phrases that indicate boolean configuration flags
# rather than physical quantities.
_FLAG_PHRASES: tuple[str, ...] = (
    "flag = 1",
    "flag = 0",
    "flag if",
    "1 if",
    "0 if not",
)


def qualify_dd(candidate: SourceCandidate) -> Qualification:
    """Qualify a DD path for standard name generation.

    Runs structural checks in cost order (cheap string checks first).
    All semantic quality judgments are delegated to the LLM compose step.

    Args:
        candidate: Normalized DD source candidate.

    Returns:
        ``Qualification`` with eligible=True if the path should proceed
        to LLM composition, an ``assigned`` result naming the existing
        identity the path realizes, or a skip/not_physical result with
        reason codes.
    """
    # --- Structural checks (Python predicates) ---

    # A "time" leaf whose record names no physical time is the coordinate its
    # sibling data are sampled on. Every such path realizes the one shared time
    # name, whatever its depth or node category, so it is settled here rather
    # than composed: a time base that reached the composer could be minted a
    # second name for the same coordinate.
    path = candidate.source_id
    leaf = path.rsplit("/", 1)[-1] if "/" in path else path
    if leaf == "time" and not _is_time_quantity(candidate):
        return assign(SHARED_TIME_BASE_NAME, "shared_time_base")

    # A temporal leaf under another spelling — a time array along an orbit, a
    # vector within a plunge, a set of stamps for a topic — is the same
    # coordinate, and is settled here for the same reason. A leaf that names a
    # single instant ("onset time", "stop time") or a length ("time width")
    # names a time quantity instead and is left for composition.
    if leaf != "time" and leaf.startswith("time") and _names_time_set(candidate):
        return assign(SHARED_TIME_BASE_NAME, "shared_time_base")

    node_category = candidate.metadata.get("node_category", "")
    if node_category not in SN_SOURCE_CATEGORIES:
        return not_physical(
            "node_category_ineligible",
            f"DD node category {node_category!r} is not eligible for standard names.",
        )

    # S0: String-typed leaves — names, descriptions, identifiers.
    # Match STR_0D / STR_1D (string scalars/arrays) via the trailing underscore —
    # NOT STRUCTURE / STRUCT_ARRAY, which also begin "STR" but are signal
    # containers admitted by the leaf-invariant signal signature.
    if candidate.value_type and candidate.value_type.startswith("STR_"):
        return skip(
            "string_data_type",
            f"String-typed leaf ({candidate.value_type}) — not a physical quantity.",
        )

    # S1: Duplicate IDS — core_instant_changes duplicates core_profiles.
    ids_name = candidate.metadata.get("ids_name", "")
    if ids_name == "core_instant_changes":
        return skip(
            "duplicate_ids",
            "core_instant_changes duplicates core_profiles quantities "
            "with change_in_* prefixes.",
        )

    # S2: Error companion fields — defensive catch for any that pass
    # the node_category gate.
    if any(suffix in path for suffix in _ERROR_SUFFIXES):
        return skip(
            "error_companion_field",
            f"Error companion field ({path.rsplit('/', 1)[-1]}).",
        )

    # S3: Placeholder / generic-container leaves.
    if _PLACEHOLDER_RE.match(leaf):
        return skip(
            "placeholder_container",
            f"Generic container leaf ({leaf}) — describes data type, not physics.",
        )

    hierarchy = candidate.hierarchy

    # S4: A /process/ subtree is no longer rejected wholesale. The concrete
    # quantity is stated by the path and its documentation; the composer reads
    # the process context and either names the path, records a vocabulary gap,
    # or refuses with its reason.

    # S5: Unit eligibility — mixed units are ineligible by definition.
    if candidate.unit == "mixed":
        return skip(
            "dd_unit_mixed_non_standard",
            "DD unit is 'mixed' — heterogeneous dimensions are "
            "non-standard and ineligible for standard names.",
        )

    # S6: Unparseable units.
    if candidate.unit and _is_unparseable_unit(candidate.unit):
        return skip(
            "dd_unit_unresolvable",
            f"Unit '{candidate.unit}' is not a valid SI expression.",
        )

    # S7: Local coordinate frame unit-vector components are geometric
    # quantities (direction cosines of an axis in the instrument frame) and
    # pass to composition like any other geometry leaf.

    # S9: GGD grid topology subtree — structural mesh metadata defining
    # spaces, subsets, coordinate types. Physics values live under ggd/*
    # (not grid_ggd/*). The object geometry and measure leaves are the
    # exception: they are the mesh's node coordinates and cell measures, which
    # are geometric quantities a standard name states.
    if "grid_ggd" in hierarchy and leaf not in _GGD_PHYSICAL_LEAVES:
        return skip(
            "ggd_structural_metadata",
            "GGD grid topology subtree (grid_ggd) — structural mesh "
            "metadata, not a physical observable.",
        )

    # S10: GGD grid back-reference indices — integer bookkeeping fields
    # inside ggd/* that reference grid definitions.
    if "ggd" in hierarchy and leaf in ("grid_index", "grid_subset_index"):
        return skip(
            "ggd_structural_metadata",
            f"GGD grid back-reference ({leaf}) — structural bookkeeping "
            "index into grid_ggd topology, not a physical quantity.",
        )

    # S11: Configuration flags — boolean switches (INT_0D/INT_1D, no
    # units, flag-style documentation) that describe calculation setup.
    if _is_configuration_flag(candidate):
        return not_physical(
            "configuration_flag",
            "Boolean configuration flag (INT data type, no units, "
            "flag-style documentation) — describes setup, not a quantity.",
        )

    return ELIGIBLE


def _is_time_quantity(candidate: SourceCandidate) -> bool:
    """Return True if the record names a physical time or a duration.

    A phrase counts only as whole words, so the letters inside "time offset"
    never read as the phrase "time of". A record that calls itself a base,
    axis, grid, sample set or window describes a sampling coordinate whichever
    time word its sentence also carries, so a duration inside that sentence
    does not make it a measurement.
    """
    for text in (
        candidate.documentation or "",
        candidate.description or "",
    ):
        lowered = text.lower()
        if not _TIME_QUANTITY_RE.search(lowered):
            continue
        if _TIME_AXIS_MARKERS & set(_WORD_RE.findall(lowered)):
            continue
        return True
    return False


def _names_time_set(candidate: SourceCandidate) -> bool:
    """Return True if the record names the set of instants it is.

    A record that calls itself a time array, a time vector, a sampling base or
    a set of stamps describes the coordinate along which its sibling data are
    sampled. A record that names a single instant or a length is a time
    quantity, however its leaf is spelled, so the quantity test settles it
    first.
    """
    if _is_time_quantity(candidate):
        return False
    return names_time_set(candidate.documentation) or names_time_set(
        candidate.description
    )


def names_time_set(text: str | None) -> bool:
    """Return True if *text* names the set of instants the record is.

    A record whose times are selected from another record's time array — "the
    time slices used from the time array of the measurement source data" —
    names instants it reports, not an axis it orders; the array belongs to the
    other record, so this one is a time quantity.
    """
    if not text:
        return False
    lowered = text.lower()
    if any(phrase in lowered for phrase in _TIME_BORROWED_SET_PHRASES):
        return False
    return any(phrase in lowered for phrase in _TIME_SET_PHRASES)


def _is_configuration_flag(candidate: SourceCandidate) -> bool:
    """Return True if *candidate* looks like a boolean configuration flag."""
    if candidate.value_type not in ("INT_0D", "INT_1D"):
        return False
    if candidate.unit and candidate.unit not in ("", "-", "none"):
        return False
    doc = (candidate.documentation or "").lower()
    return any(phrase in doc for phrase in _FLAG_PHRASES)


def _is_unparseable_unit(unit: str) -> bool:
    """Return True if *unit* cannot be parsed as a valid SI expression."""
    if not unit or not unit.strip():
        return True
    unit = unit.strip()
    # Dimensionless sentinels are valid.
    if unit in ("1", "dimensionless", "-", "none"):
        return False
    # Whitespace in unit string.
    if re.search(r"\s", unit):
        return True
    # Non-numeric exponents (e.g., m^dimension).
    if re.search(r"\^[a-zA-Z]", unit):
        return True
    # Attempt pint parse.
    try:
        from iter_codex.units import normalize_unit_symbol

        normalize_unit_symbol(unit)
    except Exception:
        return True
    return False
