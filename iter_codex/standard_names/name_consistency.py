"""One quantity, one name.

A data-dictionary quantity appears on many paths: the same physical quantity is
carried in several IDSs, at several structural levels, and under several
populations. Composition sees one path at a time, so it can name the same
quantity differently on different paths unless the paths are composed together
and the run adopts one spelling for the quantity.

This module defines the quantity a name belongs to and picks one name for it.
The identity is the data-dictionary leaf quantity, and the path is part of the
identity wherever the leaf alone does not name a quantity:

- A leaf that names a coordinate, a grid axis or a placeholder keeps the path
  context, because the rules require such a name to state its owner: a
  coordinate of an iron core and a coordinate of an antenna strap are different
  names.
- A leaf that names a property of whatever carries it — a latency, a duration,
  a Stokes parameter, a tensor form — keeps the path that carries it, because
  the property belongs to that object: a pellet injector's latency and a valve's
  are different quantities that happen to share a word.
- A path segment that states a moment, order or harmonic index is part of the
  identity: a Bessel 0 moment and a Bessel 1 moment are different quantities
  even where the leaves agree.
- A quantity carried under a ``state`` container is identified with its
  population as well, because the populations are different quantities: a
  vibrational level of an ion and of a neutral are not one quantity and one
  spelling cannot serve both, so each population adopts one spelling of its own.

Two paths merge only when their keys are equal, which is the demand that the
composed names agree on everything except spelling.

The spelling adopted for a quantity is the shortest one it was composed to that
states its population, because a quantity's population is what tells it apart
among quantities that share a lemma, and the remaining qualifiers a path states
— its zone, IDS or structural level — belong to the definition. Ties go to the
reader's lower break probability. Adoption rewrites only the spelling; a
path's definition and unit are untouched.

Adoption is off by default. A merge of two quantities cannot be repaired by a
later review of one name, so the step runs only where a run asks for it.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

# A leaf that names a coordinate, a grid axis or a placeholder. A name for one
# of these must state the object it belongs to, so the identity keeps the path
# context. Every other leaf names a quantity whose location and population
# belong to the definition rather than to its name.
STRUCTURAL_LEAVES = frozenset(
    {
        "r",
        "z",
        "phi",
        "theta",
        "theta_straight",
        "x",
        "y",
        "x1",
        "x2",
        "x3",
        "y1",
        "y2",
        "y3",
        "dim1",
        "dim2",
        "dim3",
        "rho",
        "rho_tor",
        "rho_pol_norm",
        "value",
        "values",
        "measure",
        "bins",
        "geometry",
        "geometry_2d",
        "geometry_3d",
        "outline",
        "surface",
        "width",
        "height",
        "radius",
        "centre",
        "center",
        "first_point",
        "second_point",
        "object",
        "grid",
        "implicit_part",
        "coefficient",
        "fraction",
    }
)

# A leaf that names a property of whatever carries it rather than a quantity in
# its own right: a latency belongs to the injector that has the latency, a
# Stokes parameter to the measurement it came from, a tensor form to the
# coordinate system that states it. Two such leaves with the same word are
# different quantities, so the identity keeps the path that carries them.
PROPERTY_LEAVES = frozenset(
    {
        "latency",
        "delay",
        "duration",
        "time_width",
        "exposure_time",
        "rise_time",
        "fall_time",
        "decay_time",
        "s0",
        "s1",
        "s2",
        "s3",
        "tensor_contravariant",
        "tensor_covariant",
    }
)

# A path segment that states a moment, order or harmonic index. Paths whose
# leaves agree but whose segments state different orders carry different
# quantities: a Bessel 0 moment is not a Bessel 1 moment.
ORDER_SEGMENT = re.compile(r"(?:^|_)(?:bessel|moment|order|harmonic|mode)_\d+$")


def quantity_key(path: str, unit: str | None = None) -> tuple:
    """The quantity a data-dictionary path carries, as an identity tuple.

    The unit separates a quantity's dimensioned forms (a density and a density
    gradient are not one quantity). A leaf under a ``state`` container is
    identified with its population, because a state quantity of an ion and of a
    neutral are different quantities. A structural or property leaf keeps the
    path that carries it, and a segment stating a moment or order index joins
    the identity.
    """
    parts = [segment for segment in path.rstrip("/").split("/") if segment]
    if not parts:
        return ("", None, None, None)
    leaf = parts[-1]
    if leaf in STRUCTURAL_LEAVES:
        owner = "/".join(parts[1:]) if len(parts) > 1 else leaf
        return (owner, leaf, unit, None)
    above = parts[:-1]
    population = None
    if len(parts) >= 3 and parts[-2] == "state":
        population = parts[-3]
        above = parts[:-2]
    if leaf in PROPERTY_LEAVES:
        return ("/".join(above), leaf, unit, population)
    order = next((seg for seg in reversed(above) if ORDER_SEGMENT.search(seg)), "")
    return (leaf, unit, order, population)


@dataclass
class SpellingChoice:
    """One quantity and the spelling its paths adopt."""

    key: tuple
    spelling: str
    paths: list[str] = field(default_factory=list)
    before: dict[str, str] = field(default_factory=dict)


def group_quantities(entries: dict[str, dict]) -> dict[tuple, list[str]]:
    """Group path keys by the quantity they carry.

    ``entries`` maps a path to a record carrying at least ``name`` and
    ``unit``. Quantities carried by one path are omitted: there is no other
    spelling for them to agree with.
    """
    groups: dict[tuple, list[str]] = defaultdict(list)
    for path, entry in entries.items():
        groups[quantity_key(path, entry.get("unit"))].append(path)
    return {key: paths for key, paths in groups.items() if len(paths) > 1}


def _tokens(name: str) -> int:
    return name.count("_") + 1


def _rank(entry: dict, spellings: Counter, population: str | None) -> tuple:
    """Rank a candidate for its quantity.

    A spelling that states the quantity's population wins, because the
    populations are separate quantities: if each adopted its shortest spelling
    they would adopt the same words and one name would carry two quantities.
    Among spellings alike on that preference the shortest wins, because the
    other qualifiers a path already states — its zone, IDS or structural level
    — belong to the definition, not to the name. Ties go to the reader's lower
    break probability, then to the spelling more paths produced, then to the
    alphabetically first, so the choice is deterministic.
    """
    probability = entry.get("probability")
    name = entry["name"]
    states_population = population is not None and population in name.split("_")
    return (
        0 if states_population else 1,
        _tokens(name),
        probability if probability is not None else 1.0,
        -spellings[name],
        name,
    )


def adopt_for_run(entries: dict[str, dict]) -> tuple[dict[str, str], list[dict]]:
    """Adopt one spelling per quantity when the run asks for it.

    The setting is off by default: a run that merges two quantities cannot
    recover them from the names afterwards, so adoption is a choice a run
    makes rather than a step every run takes.
    """
    from iter_codex.settings import get_name_adoption_enabled

    if not get_name_adoption_enabled():
        return {path: entry["name"] for path, entry in entries.items()}, []
    return adopt_one_spelling(entries)


def adopt_one_spelling(entries: dict[str, dict]) -> tuple[dict[str, str], list[dict]]:
    """Adopt one spelling for every quantity carried by more than one path.

    Returns the adopted name for every path and the changes made. A path whose
    quantity is carried alone keeps the name composition gave it.
    """
    names = {path: entry["name"] for path, entry in entries.items()}
    changes: list[dict] = []
    for key, paths in sorted(group_quantities(entries).items()):
        spellings = Counter(names[path] for path in paths)
        chosen_path = min(
            paths, key=lambda path: _rank(entries[path], spellings, key[3])
        )
        chosen = names[chosen_path]
        for path in paths:
            if names[path] != chosen:
                changes.append(
                    {
                        "path": path,
                        "before": names[path],
                        "after": chosen,
                        "quantity": key,
                    }
                )
                names[path] = chosen
    return names, changes
