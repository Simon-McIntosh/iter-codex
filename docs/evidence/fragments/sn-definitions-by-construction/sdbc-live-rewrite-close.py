"""Closing census of the live standard-name catalog after the settled rewrite.

Measures every clause of the wording section's done-when over every live name,
after the family re-render landed. The live graph is read only. The one place
this script writes is a disposable Neo4j it starts itself, which carries the
plants the census has to report: a species family with one member rendered
from a different sentence, an operator name stating no form of its operator,
one carrying a variant, and a name whose source's enclosing structure states
an equivalent-electron basis while its identifier does not.

Phases: ``live``, ``planted``, ``figure``, ``seat``. Each phase writes the
census JSON before the next begins, so a phase that fails keeps the phases
before it.
"""

from __future__ import annotations

import argparse
import collections
import importlib.util
import json
import os
import re
import sys
import traceback
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
OUT = HERE / "sdbc-live-rewrite-close.json"
#: The seat's per-name verdicts, appended as each batch lands so a cut run
#: keeps what it paid for. The record is above the size a repository file may
#: carry, so it is written outside the tree; point the variable at it to replay
#: the verdicts instead of paying for the run again.
SEAT_PARTIAL = Path(
    os.environ.get("SDBC_SEAT_VERDICTS")
    or (HERE / ".sdbc-live-rewrite-close-seat.jsonl")
)
FIGURE = (
    REPO
    / "docs"
    / "figures"
    / "sn-definitions-by-construction"
    / "sdbc-live-rewrite-close"
    / "clauses-after-the-rewrite.svg"
)

if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

#: The two family members the earlier record names as its exceptions.
FAMILY_EXCEPTIONS = (
    "volume_averaged_carbon_ion_density",
    "flux_surface_averaged_toroidal_helium_4_ion_velocity_at_plasma_boundary",
)

#: The family the lead has not approved a sentence for.
WITHDRAWN_FAMILY_MEMBERS = (
    "flux_surface_averaged_carbon_ion_density_at_plasma_boundary",
    "flux_surface_averaged_nitrogen_ion_density_at_plasma_boundary",
    "flux_surface_averaged_tritium_ion_density_at_plasma_boundary",
)

#: Costs the rewrite's own records attribute to it, by record and key path.
SPEND_RECORDS = (
    ("first rewrite pass", "live-rewrite-bulk.json", ("spend", "node_total_usd"), 90.0),
    (
        "family wording pass",
        "family-wording-pass.json",
        ("spend", "pass_total_usd"),
        30.0,
    ),
    (
        "equivalent-electron renames",
        "equivalent-electron-renames.json",
        ("spend_total_usd",),
        8.0,
    ),
    (
        "held names refine pass",
        "held-names-refine-pass.json",
        ("spend", "total_usd"),
        20.0,
    ),
)

#: The family re-render states its spend in its own page and nowhere in JSON.
FAMILY_RERENDER_SPEND_USD = 44.44
FAMILY_RERENDER_CEILING_USD = 30.0
SECTION_CEILING_USD = 150.0

#: The one paid name-definition re-run, as its own log reports it. The phase
#: replays its verdicts from the run's per-name cache at no cost, so the run's
#: cost is stated here rather than derived from a replay that spends nothing.
SEAT_RUN_COST_USD = 9.1574


def _frozen_census():
    spec = importlib.util.spec_from_file_location(
        "rewrite_closing_census", HERE / "rewrite-closing-census.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CENSUS = _frozen_census()
OPERATORS = CENSUS.OPERATORS


def load_census() -> dict[str, Any]:
    if OUT.exists():
        return json.loads(OUT.read_text())
    return {
        "schema": "sdbc-live-rewrite-close/1",
        "node": "sdbc-live-rewrite-close",
        "plan_section": "sn-definitions-by-construction#s6",
        "phases": {},
    }


def save_census(census: dict[str, Any]) -> None:
    tmp = OUT.with_name(OUT.name + ".partial")
    tmp.write_text(json.dumps(census, indent=1, sort_keys=True) + "\n")
    tmp.replace(OUT)


def definition_text(row: dict[str, Any]) -> str:
    return (
        (row.get("description") or "") + "\n" + (row.get("documentation") or "")
    ).strip()


def canonical_form(sentence: str) -> str:
    from iter_codex.standard_names.harmonize import written_part_form

    return written_part_form(sentence, sentence)


# --------------------------------------------------------------- operator clause
def operator_clause(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Each operator's population, who carries its stored sentence, who does not.

    Populated from what each definition actually writes, never from the stored
    sentence, so a name that states the operator in other words is reported as
    a variant and one that never names it as an omission. Every name that does
    not carry the sentence is listed with the reason and, where a definition
    exists, the wording that stands in its place.
    """

    from iter_codex.standard_names.harmonize import shared_part_form_counts

    out = {}
    for operator in OPERATORS:
        names = [row for row in rows if operator in row["id"]]
        sentence = CENSUS.operator_sentence(operator, rows)
        entry: dict[str, Any] = {
            "population": len(names),
            "population_names": sorted(row["id"] for row in names),
            "stored_sentence": sentence,
        }
        if sentence and names:
            canon = canonical_form(sentence)
            forms = shared_part_form_counts(
                names, lambda _entry_row, text=sentence: text
            )
            carrying = sorted(forms.get(canon, []))
            omitted = sorted(forms.get("<omitted>", []))
            variants = {
                form: sorted(members)
                for form, members in forms.items()
                if form not in (canon, "<omitted>")
            }
            by_id = {row["id"]: row for row in names}
            phrase = CENSUS.operator_phrase_re(operator)
            not_carrying = []
            for name in omitted:
                text = definition_text(by_id[name])
                not_carrying.append(
                    {
                        "name": name,
                        "reason": (
                            "carries no description and no documentation"
                            if not text
                            else "states no form of the operator"
                        ),
                        "names_the_concept": bool(phrase.search(text)),
                        "definition": " ".join(text.split())[:400],
                    }
                )
            for form, members in variants.items():
                for name in members:
                    text = definition_text(by_id[name])
                    not_carrying.append(
                        {
                            "name": name,
                            "reason": "states a variant of the operator's sentence",
                            "form": form[:240],
                            "names_the_concept": bool(phrase.search(text)),
                            "definition": " ".join(text.split())[:400],
                        }
                    )
            entry.update(
                {
                    "canonical_carrying": len(carrying),
                    "carrying_names": carrying,
                    "form_count": len(forms),
                    "omitted_count": len(omitted),
                    "omitted_names": omitted,
                    "variant_form_count": len(variants),
                    "variants": variants,
                    "not_carrying_count": len(not_carrying),
                    "not_carrying": sorted(not_carrying, key=lambda i: i["name"]),
                }
            )
        else:
            entry.update(
                {
                    "canonical_carrying": 0 if names else None,
                    "carrying_names": [],
                    "form_count": None,
                    "omitted_count": 0,
                    "omitted_names": [],
                    "variant_form_count": 0,
                    "variants": {},
                    "not_carrying_count": len(names),
                    "not_carrying": [
                        {"name": row["id"], "reason": "no stored sentence resolved"}
                        for row in names
                    ],
                }
            )
        out[operator] = entry
    return out


def operator_before_derivation(operator: str) -> dict[str, Any]:
    """The same measure after the first rewrite, derived from the closing census.

    The record holds each operator's forms against their member names and no
    field for the count of names carrying the stored sentence. It is derived
    here by taking the form the stored sentence itself yields and reading the
    members listed under that key; every other form, and the omission key, is
    not carrying it.
    """

    before = CENSUS.load_census()["phases"]["live"]["operators"]
    entry = before.get(operator) or {}
    sentence = entry.get("stored_sentence")
    forms = entry.get("forms") or {}
    if not sentence or not forms:
        return {"derivable": False, "population": entry.get("name_count")}
    canon = canonical_form(sentence)
    carrying = len(forms.get(canon, []))
    return {
        "derivable": True,
        "population": entry.get("name_count"),
        "canonical_carrying": carrying,
        "omitted": len(forms.get("<omitted>", [])),
        "variant_forms": len([k for k in forms if k not in (canon, "<omitted>")]),
        "form_count": entry.get("form_count"),
        "derivation": (
            "forms keyed by normalized wording in rewrite-closing-census.json; "
            f"the stored sentence's own form is {canon[:120]!r}"
        ),
        "source": "rewrite-closing-census.json phases.live.operators",
    }


# ----------------------------------------------------------------- family clause
def family_clause(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Each stored species family, and every member's distance from its sentence."""

    from iter_codex.standard_names.docs_gates import (
        SPECIES_FAMILY_SENTENCES,
        species_family,
        species_family_description,
        species_family_sentence,
    )

    members: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for row in rows:
        family = species_family(row["id"])
        if family is not None:
            members[family[0]].append(row)
    families = {}
    at_one = []
    for key in sorted(SPECIES_FAMILY_SENTENCES):
        rows_in = sorted(members.get(key, []), key=lambda item: item["id"])
        carrying_doc = []
        description_is_sentence = []
        not_carrying = []
        for row in rows_in:
            name = row["id"]
            sentence = species_family_sentence(name) or ""
            flat_sentence = " ".join(sentence.split())
            flat_documentation = " ".join((row["documentation"] or "").split())
            if flat_sentence and flat_sentence in flat_documentation:
                carrying_doc.append(name)
            else:
                not_carrying.append(
                    {
                        "name": name,
                        "score_docs": row.get("score_docs"),
                        "name_stage": row.get("name_stage"),
                        "docs_stage": row.get("docs_stage"),
                        "reason": (
                            "carries no documentation"
                            if not flat_documentation
                            else "documentation does not carry the family sentence"
                        ),
                        "documentation": " ".join(flat_documentation.split())[:300],
                    }
                )
            if (row["description"] or "") == (
                species_family_description(name) or "\x00"
            ):
                description_is_sentence.append(name)
        families[key] = {
            "member_count": len(rows_in),
            "carrying_sentence": len(carrying_doc),
            "description_is_sentence": len(description_is_sentence),
            "not_carrying": not_carrying,
            "members": [row["id"] for row in rows_in],
        }
        if rows_in and len(carrying_doc) == len(rows_in):
            at_one.append(key)
    description_total = sum(
        entry["description_is_sentence"] for entry in families.values()
    )
    member_total = sum(entry["member_count"] for entry in families.values())
    carrying_total = sum(entry["carrying_sentence"] for entry in families.values())
    not_carrying_names = sorted(
        item["name"] for entry in families.values() for item in entry["not_carrying"]
    )
    return {
        "measure": (
            "a family is at one wording when every member's documentation carries "
            "its family's stored sentence rendered for that member's species; the "
            "description is read separately because the review seat may rewrite it"
        ),
        "family_count": len(SPECIES_FAMILY_SENTENCES),
        "families_with_members": len(families),
        "member_count": member_total,
        "families_at_one_wording": len(at_one),
        "at_one_wording_families": at_one,
        "members_carrying_the_sentence": carrying_total,
        "descriptions_equal_to_the_sentence": description_total,
        "not_carrying_names": not_carrying_names,
        "named_exceptions": list(FAMILY_EXCEPTIONS),
        "not_carrying_matches_named_exceptions": not_carrying_names
        == sorted(FAMILY_EXCEPTIONS),
        "families": families,
        "earlier_template_measure": CENSUS.family_census(rows),
    }


def withdrawn_family(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The three members of the sentence the lead has not approved."""

    by_id = {row["id"]: row for row in rows}
    return {
        "note": (
            "the 24th family's sentence was never put to the lead; its registry "
            "key is deleted and its members carry their own reviewed wording"
        ),
        "members": [
            {
                "name": name,
                "present": name in by_id,
                "description": (by_id.get(name) or {}).get("description"),
                "documentation": (by_id.get(name) or {}).get("documentation"),
                "score_docs": (by_id.get(name) or {}).get("score_docs"),
            }
            for name in WITHDRAWN_FAMILY_MEMBERS
        ],
    }


# --------------------------------------------------------------- population clause
def population_clause(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The ruled species-population statement, family by family.

    The population is every member of a stored species family whose sentence
    contains the ruled statement, which is every density family: the statement
    is part of the family's own sentence, so a member that does not write it
    has left its family. The broader ``is_species_density_name`` reading is
    reported beside it as a secondary measure, with the caveat that its
    contradiction detector fires on text the definition itself negates.
    """

    from iter_codex.standard_names.docs_gates import (
        SPECIES_FAMILY_SENTENCES,
        SPECIES_POPULATION_SENTENCE,
        is_species_density_name,
        population_contradiction,
        species_family,
    )
    from iter_codex.standard_names.harmonize import written_part_form

    families: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for row in rows:
        family = species_family(row["id"])
        if family is not None:
            families[family[0]].append(row)
    measured = {}
    carrying_total = 0
    member_total = 0
    not_carrying: list[dict[str, Any]] = []
    for key in sorted(SPECIES_FAMILY_SENTENCES):
        if SPECIES_POPULATION_SENTENCE not in SPECIES_FAMILY_SENTENCES[key]:
            continue
        members = sorted(families.get(key, []), key=lambda item: item["id"])
        carrying = []
        departed = []
        for row in members:
            form = written_part_form(
                row["documentation"] or "", SPECIES_POPULATION_SENTENCE
            )
            if form == "<omitted>":
                departed.append(
                    {
                        "name": row["id"],
                        "reason": "documentation does not write the ruled statement",
                        "definition": " ".join(definition_text(row).split())[:300],
                    }
                )
            else:
                carrying.append(row["id"])
        measured[key] = {
            "member_count": len(members),
            "carrying": len(carrying),
            "carrying_names": carrying,
            "not_carrying": departed,
        }
        member_total += len(members)
        carrying_total += len(carrying)
        not_carrying.extend(departed)

    in_a_family = {row["id"] for row in rows if species_family(row["id"]) is not None}
    species = [row for row in rows if is_species_density_name(row["id"])]
    stating = 0
    contradictions = []
    outside = []
    for row in species:
        text = definition_text(row)
        carries = (
            written_part_form(row["documentation"] or "", SPECIES_POPULATION_SENTENCE)
            != "<omitted>"
        )
        if carries:
            stating += 1
        phrase = population_contradiction(row["id"], text)
        if phrase:
            contradictions.append({"name": row["id"], "phrase": phrase})
    for row in rows:
        name = row["id"]
        if (
            name in in_a_family
            or not name.endswith("density")
            or name.startswith("ratio_of_")
        ):
            continue
        if not any(
            part in f"_{name}_"
            for part in (
                "neon",
                "carbon",
                "argon",
                "iron",
                "tungsten",
                "helium",
                "hydrogen",
                "deuterium",
                "tritium",
                "total_hydrogenic",
                "hydrogenic",
                "boron",
                "nitrogen",
                "oxygen",
                "lithium",
                "beryllium",
                "krypton",
                "xenon",
            )
        ):
            continue
        carries = (
            written_part_form(row["documentation"] or "", SPECIES_POPULATION_SENTENCE)
            != "<omitted>"
        )
        if "neutral" in name:
            classification = "names neutrals in its identifier"
        elif "charge_state" in name:
            classification = "names a single charge state in its identifier"
        else:
            classification = "bare species density outside the family registry"
        outside.append(
            {
                "name": name,
                "classification": classification,
                "carries_the_statement": carries,
                "documentation": " ".join(definition_text(row).split())[:300],
            }
        )
    outside_not_carrying = [
        item
        for item in outside
        if not item["carries_the_statement"]
        and item["classification"].startswith("bare species density")
    ]
    return {
        "ruled_statement": SPECIES_POPULATION_SENTENCE,
        "population_rule": (
            "the members of every stored species family whose sentence contains "
            "the ruled statement: a member that does not write it has left its family"
        ),
        "families_measured": len(measured),
        "member_count": member_total,
        "carrying": carrying_total,
        "not_carrying": len(not_carrying),
        "not_carrying_names": sorted(item["name"] for item in not_carrying),
        "not_carrying_detail": sorted(not_carrying, key=lambda item: item["name"]),
        "families": measured,
        "outside_the_families": outside,
        "outside_the_families_not_carrying": outside_not_carrying,
        "secondary_is_species_density_name": {
            "measure": (
                "names is_species_density_name accepts, which reaches beyond the "
                "families; its population_contradiction fires on a neutral mention "
                "the definition itself negates, so its contradiction count is an "
                "upper bound on names stating the opposite population"
            ),
            "population": len(species),
            "stating_the_statement": stating,
            "contradiction_count": len(contradictions),
            "contradictions": sorted(contradictions, key=lambda item: item["name"]),
        },
    }


# ------------------------------------------------------- equivalent-electron clause
EE_QUERY = """
MATCH (sn:StandardName)
WHERE coalesce(sn.name_stage, '') <> 'superseded'
MATCH (src:StandardNameSource)-[:PRODUCED_NAME]->(sn)
WHERE src.id STARTS WITH 'dd:'
WITH sn, src, substring(src.id, 3) AS path_lower
MATCH (leaf:IMASNode {path_lower: path_lower})
OPTIONAL MATCH (leaf)-[:HAS_PARENT*1..4]->(ancestor:IMASNode)
WITH sn, src, leaf, collect(DISTINCT ancestor) AS ancestors
RETURN sn.id AS id,
       src.id AS source,
       leaf.path_lower AS leaf_path,
       coalesce(leaf.documentation, '') AS leaf_documentation,
       [a IN ancestors | {path: a.path_lower, documentation: coalesce(a.documentation, '')}] AS ancestors
ORDER BY sn.id
"""

EE_PATTERN = re.compile(r"equivalent[\s\-]+electron", re.IGNORECASE)


class SessionClient:
    """Minimal ``query`` adapter so the same census reads a disposable graph."""

    def __init__(self, driver: Any) -> None:
        self.driver = driver

    def query(self, cypher: str, **params: Any) -> list[dict[str, Any]]:
        with self.driver.session() as session:
            return [dict(record) for record in session.run(cypher, **params)]


def ee_evidence(client: Any) -> dict[str, list[dict[str, Any]]]:
    evidence: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for row in client.query(EE_QUERY):
        leaf_text = row.get("leaf_documentation") or ""
        stating = []
        if EE_PATTERN.search(leaf_text):
            stating.append(
                {"where": "leaf", "path": row.get("leaf_path"), "text": leaf_text[:400]}
            )
        for ancestor in row.get("ancestors") or []:
            text = (ancestor or {}).get("documentation") or ""
            if EE_PATTERN.search(text):
                stating.append(
                    {
                        "where": "enclosing structure",
                        "path": (ancestor or {}).get("path"),
                        "text": text[:400],
                    }
                )
        if stating:
            evidence[row["id"]].append(
                {"source": row.get("source"), "stating": stating}
            )
    return evidence


def equivalent_electron_clause(
    client: Any,
    rows: list[dict[str, Any]],
    recorded: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Names whose source states an equivalent-electron basis and their identifier.

    The leaf's own text and every enclosing structure up to four levels are
    read through the source's Data Dictionary path and the Data Dictionary's
    HAS_PARENT walk. A name carries the qualifier when its identifier states
    it; every other member is listed with the text that states the basis. The
    first rewrite's recorded class is verified row by row against the live
    identities.
    """

    evidence = ee_evidence(client)
    carrying = sorted(name for name in evidence if "equivalent_electron" in name)
    not_carrying = sorted(
        name for name in evidence if "equivalent_electron" not in name
    )
    live_ids = {row["id"] for row in rows}

    class_verification = []
    if recorded:
        for entry in recorded:
            old_id = (entry.get("old_identity") or {}).get("id")
            new_id = (entry.get("live_identity") or {}).get("id")
            class_verification.append(
                {
                    "old_identity": old_id,
                    "live_identity": new_id,
                    "outcome": entry.get("outcome"),
                    "basis": entry.get("basis"),
                    "old_identity_live": old_id in live_ids,
                    "live_identity_live": new_id in live_ids,
                    "live_identity_carries_qualifier": "equivalent_electron"
                    in (new_id or ""),
                    "live_identity_in_population": new_id in evidence,
                    "left_reason": entry.get("left_reason"),
                }
            )
    outcomes = collections.Counter(item["outcome"] for item in class_verification)
    left = [
        item
        for item in class_verification
        if item["outcome"]
        not in ("renamed", "renamed_already_renamed", "renamed_review_not_accepted")
    ]
    return {
        "measure": (
            "a live name whose Data Dictionary source states an equivalent-electron "
            "counting basis on the leaf or on an enclosing structure; carrying is "
            "the identifier stating equivalent_electron"
        ),
        "population": len(evidence),
        "population_names": sorted(evidence),
        "carrying": len(carrying),
        "carrying_names": carrying,
        "not_carrying": len(not_carrying),
        "not_carrying_names": not_carrying,
        "source_evidence": {name: evidence[name] for name in not_carrying},
        "recorded_class": {
            "count": len(class_verification),
            "outcomes": dict(sorted(outcomes.items())),
            "verification": sorted(
                class_verification, key=lambda item: item["old_identity"] or ""
            ),
            "left": left,
        },
    }


# ------------------------------------------------------------ reading adjustments
SCORE_EPSILON = 1e-9


def score_breakdown(scores: dict[str, Any]) -> dict[str, Any]:
    """Split the frozen score reading into genuinely below, at, and unscored.

    A stored score of ``0.8499999999999999`` is the publishing threshold as
    floating point represents it, not a name that fell below it; counting it as
    below would report eight failures that are one rounding artefact.
    """

    threshold = scores["threshold"]
    strictly_below = []
    at_threshold = []
    no_score = []
    for item in scores["held"]:
        score = item["score"]
        if score is None:
            no_score.append(item)
        elif abs(score - threshold) <= SCORE_EPSILON:
            at_threshold.append(item)
        else:
            strictly_below.append(item)
    return {
        "threshold": threshold,
        "strictly_below": strictly_below,
        "strictly_below_count": len(strictly_below),
        "at_threshold_float_representation": at_threshold,
        "at_threshold_count": len(at_threshold),
        "no_documentation_score": no_score,
        "no_documentation_score_count": len(no_score),
        "frozen_held_count": scores["held_count"],
    }


def unit_delta(units: dict[str, Any]) -> dict[str, Any]:
    """The duplicate spellings beside the earlier reading, naming what is new."""

    earlier = CENSUS.load_census()["phases"]["live"]["units"]
    earlier_quantities = {
        item.get("quantity") for item in earlier["duplicate_quantities"]
    }
    current = units["duplicate_quantities"]

    def quantity_of(item):
        return item.get("quantity") if isinstance(item, dict) else item

    new = [item for item in current if quantity_of(item) not in earlier_quantities]
    return {
        "earlier": {
            "name_count": earlier.get("name_count"),
            "duplicate_quantities": len(earlier["duplicate_quantities"]),
            "unresolved_duplicate_count": earlier.get("unresolved_duplicate_count"),
            "unrecorded_divergence_count": earlier.get("unrecorded_divergence_count"),
            "dimension_mismatches": len(earlier["dimension_mismatches"]),
            "unit_missing": len(earlier["unit_missing"]),
            "source": "rewrite-closing-census.json phases.live.units",
        },
        "quantities_duplicated_now": sorted(str(quantity_of(item)) for item in current),
        "new_since_the_earlier_reading": new,
        "unresolved_duplicate_count": units.get("unresolved_duplicate_count"),
    }


# ------------------------------------------------------------------ spend clause
def spend_clause(census: dict[str, Any] | None = None) -> dict[str, Any]:
    """The rewrite's spend, per record, beside its ceiling and the section total."""

    components = []
    total = 0.0
    for label, filename, path, ceiling in SPEND_RECORDS:
        file = HERE / filename
        if not file.exists():
            components.append({"record": label, "file": filename, "missing": True})
            continue
        document = json.loads(file.read_text())
        value: Any = document
        for key in path:
            value = (value or {}).get(key) if isinstance(value, dict) else None
        if value is None:
            components.append(
                {"record": label, "file": filename, "missing": list(path)}
            )
            continue
        usd = round(float(value), 4)
        components.append(
            {"record": label, "file": filename, "usd": usd, "ceiling_usd": ceiling}
        )
        total += usd
    components.append(
        {
            "record": "family re-render",
            "file": "sdbc-family-rerender.html",
            "usd": FAMILY_RERENDER_SPEND_USD,
            "ceiling_usd": FAMILY_RERENDER_CEILING_USD,
            "note": "stated in the record's own page; it carries no JSON figure",
        }
    )
    total += FAMILY_RERENDER_SPEND_USD
    seat = ((census or {}).get("phases", {}).get("seat") or {}).get("cost_usd")
    if seat is not None:
        components.append(
            {"record": "name-definition seat", "usd": round(float(seat), 4)}
        )
        total += float(seat)
    rate = None
    family = HERE / "family-wording-pass.json"
    if family.exists():
        spend = json.loads(family.read_text()).get("spend") or {}
        rate = {
            "rate_per_name_usd": spend.get("rate_per_name_usd"),
            "rated_names": spend.get("rated_names"),
        }
    return {
        "components": components,
        "total_usd": round(total, 4),
        "section_ceiling_usd": SECTION_CEILING_USD,
        "remaining_usd": round(SECTION_CEILING_USD - total, 4),
        "over_ceiling_usd": round(max(0.0, total - SECTION_CEILING_USD), 4),
        "family_pass_rate": rate,
    }


def family_spend(census: dict[str, Any]) -> dict[str, Any]:
    """Per-family member counts beside the family pass's measured rate.

    The family record carries no per-family dollar figure, so the dollar
    reading is the family's worked-member count times the record's measured
    rate per name; it is stated as derived, never as measured.
    """

    document = json.loads((HERE / "family-wording-pass.json").read_text())
    rate = (document.get("spend") or {}).get("rate_per_name_usd") or 0.0
    worked: dict[str, int] = collections.Counter()
    for entry in document.get("worked") or []:
        for family in entry.get("families") or []:
            worked[family] += 1
    out = []
    for entry in document.get("families") or []:
        family = entry.get("family")
        out.append(
            {
                "family": family,
                "member_count": entry.get("member_count"),
                "worked_members": worked.get(family, 0),
                "derived_usd": round(worked.get(family, 0) * rate, 4),
            }
        )
    return {
        "rate_per_name_usd": rate,
        "derivation": "worked members of the family times the record's measured rate",
        "families": sorted(out, key=lambda item: item["family"] or ""),
    }


# -------------------------------------------------------------------- live phase
def phase_live() -> None:
    from iter_codex.graph.client import GraphClient
    from iter_codex.standard_names.audits import live_unit_spelling_census

    census = load_census()
    rewrite = json.loads((HERE / "live-rewrite-bulk.json").read_text())
    recorded = json.loads((HERE / "equivalent-electron-renames.json").read_text())[
        "names"
    ]
    with GraphClient() as client:
        watermark_before = dict(client.query(CENSUS.WATERMARK_QUERY)[0])
        rows = CENSUS.live_rows(client)
        print(f"live names read: {len(rows)}", flush=True)
        operators = operator_clause(rows)
        for operator, entry in operators.items():
            entry["after_first_rewrite"] = operator_before_derivation(operator)
        units = live_unit_spelling_census(client)
        scores = CENSUS.score_census(rows, rewrite)
        result = {
            "watermark_before": watermark_before,
            "live_name_count": len(rows),
            "live_name_rule": "name_stage <> 'superseded', the unit census rule",
            "operators": operators,
            "operator_phrases": CENSUS.operator_phrase_census(rows),
            "families": family_clause(rows),
            "withdrawn_family": withdrawn_family(rows),
            "population": population_clause(rows),
            "units": units,
            "units_delta": unit_delta(units),
            "scores": scores,
            "score_breakdown": score_breakdown(scores),
            "sourceless": CENSUS.sourceless(client),
            "equivalent_electron": equivalent_electron_clause(client, rows, recorded),
            "earlier_readings": CENSUS.EARLIER,
        }
        watermark_after = dict(client.query(CENSUS.WATERMARK_QUERY)[0])
        result["watermark_after"] = watermark_after
        result["live_graph_write"] = (
            "none: every statement issued to the live graph is a read"
            if watermark_before == watermark_after
            else "watermark moved during the run; reported, attributed to no one"
        )
    census["phases"]["live"] = result
    census["phases"]["spend"] = spend_clause(census)
    census["phases"]["family_spend"] = family_spend(census)
    save_census(census)
    print(
        "operators:",
        {
            op: (entry["canonical_carrying"], entry["population"])
            for op, entry in result["operators"].items()
        },
        flush=True,
    )
    print(
        "families at one wording: "
        f"{result['families']['families_at_one_wording']} of "
        f"{result['families']['family_count']}; not carrying: "
        f"{len(result['families']['not_carrying_names'])}",
        flush=True,
    )
    print(
        "population: "
        f"{result['population']['carrying']} of "
        f"{result['population']['member_count']} carry the ruled statement; "
        f"not carrying {result['population']['not_carrying_names']}; "
        "outside families not carrying "
        f"{[item['name'] for item in result['population']['outside_the_families_not_carrying']]}",
        flush=True,
    )
    print(
        "equivalent electron: population "
        f"{result['equivalent_electron']['population']} carrying "
        f"{result['equivalent_electron']['carrying']} not carrying "
        f"{result['equivalent_electron']['not_carrying']}",
        flush=True,
    )
    print(
        "recorded class:",
        result["equivalent_electron"]["recorded_class"]["outcomes"],
        flush=True,
    )
    print("unit duplicates:", len(result["units"]["duplicate_quantities"]), flush=True)
    print(
        "unit new since earlier:",
        result["units_delta"]["new_since_the_earlier_reading"],
        flush=True,
    )
    print("unit mismatches:", len(result["units"]["dimension_mismatches"]), flush=True)
    print(
        "scores: strictly below "
        f"{result['score_breakdown']['strictly_below_count']}, at threshold "
        f"{result['score_breakdown']['at_threshold_count']}, no score "
        f"{result['score_breakdown']['no_documentation_score_count']}",
        flush=True,
    )
    print("sourceless:", result["sourceless"]["count"], flush=True)
    print("spend:", census["phases"]["spend"]["total_usd"], flush=True)


# ----------------------------------------------------------------- planted phase
def _free_port_pair():
    import socket

    sockets = [socket.socket(), socket.socket()]
    try:
        for sock in sockets:
            sock.bind(("127.0.0.1", 0))
        return int(sockets[0].getsockname()[1]), int(sockets[1].getsockname()[1])
    finally:
        for sock in sockets:
            sock.close()


def _start_neo4j():
    import os
    import tempfile

    import iter_codex.settings as settings
    from iter_codex.graph import temp_neo4j

    # A node without /dev/fuse cannot mount the SIF; the same image extracted
    # to a directory runs under apptainer's writable-tmpfs overlay, so the
    # sandbox path is accepted here in place of the image.
    sandbox = os.environ.get("SDBC_NEO4J_SANDBOX")
    if sandbox:
        settings.get_neo4j_image_path = lambda: Path(sandbox)

    scratch = os.environ.get("TMPDIR") or None
    directory = tempfile.TemporaryDirectory(prefix="closing-census-", dir=scratch)
    bolt_port, http_port = _free_port_pair()
    process, log = temp_neo4j.start_temp_neo4j(
        Path(directory.name), bolt_port, http_port, load_dump=False
    )
    return directory, process, log, bolt_port


def _stop_neo4j(directory, process):
    try:
        process.terminate()
        process.wait(timeout=120)
    except Exception:
        traceback.print_exc()
    finally:
        directory.cleanup()


def _planted_family_members(sentence: str) -> list[dict[str, Any]]:
    from iter_codex.standard_names.docs_gates import species_family_description

    members = []
    for species in ("argon", "neon", "carbon", "oxygen", "iron"):
        name = species + "_ion_density"
        description = species_family_description(name)
        documentation = (description or "") + " " + sentence
        if species == "carbon":
            description = "Number density of carbon ions in the scrape-off layer."
            documentation = description + " This member leaves its family's wording."
        members.append(
            {
                "id": name,
                "description": description,
                "documentation": documentation,
                "unit": "m^-3",
            }
        )
    return members


def _planted_operator_members(sentence: str) -> list[dict[str, Any]]:
    return [
        {
            "id": "flux_surface_averaged_electron_density",
            "description": "Electron density averaged over a closed flux surface.",
            "documentation": "Electron density averaged over a flux surface. "
            + sentence,
            "unit": "m^-3",
        },
        {
            "id": "flux_surface_averaged_ion_temperature",
            "description": "Ion temperature averaged over a closed flux surface.",
            "documentation": "The ion temperature of the plasma.",
            "unit": "eV",
        },
        {
            "id": "flux_surface_averaged_electron_pressure",
            "description": "Electron pressure averaged over a closed flux surface.",
            "documentation": (
                "The flux-surface average is the average of a quantity over a closed "
                "magnetic flux surface, weighted by the reciprocal of the magnitude "
                "of the poloidal flux gradient."
            ),
            "unit": "Pa",
        },
    ]


def phase_planted() -> None:
    """Plant the four census cases in a disposable graph and read them back.

    The same functions the live phase uses are run over the planted graph, so
    the reading is the census's own and not a restatement of what was planted.
    """

    from iter_codex.standard_names.docs_gates import SPECIES_POPULATION_SENTENCE

    census = load_census()
    family_sentence = SPECIES_POPULATION_SENTENCE
    operator_sentence = (
        census.get("phases", {})
        .get("live", {})
        .get("operators", {})
        .get("flux_surface_averaged", {})
        .get("stored_sentence")
    )
    if not operator_sentence:
        raise RuntimeError("the live phase has not recorded the operator sentence")
    directory, process, log, bolt_port = _start_neo4j()
    try:
        from neo4j import GraphDatabase

        family_members = _planted_family_members(family_sentence)
        operator_members = _planted_operator_members(operator_sentence)
        # The carrying control's basis is what puts it in the population. With
        # it the member is read as carrying; without it the member falls out of
        # the population and the carrying assertion must redden, which is how
        # that assertion is shown to be able to fail rather than only pass.
        carrying_basis = (
            "The enclosing structure of the control name."
            if os.environ.get("SDBC_UNPLANT_CARRYING_BASIS")
            else (
                "The enclosing structure states that the count is "
                "expressed as an equivalent-electron count."
            )
        )
        ee_members = [
            {
                "id": "planted_equivalent_count",
                "description": "The count of planted units.",
                "documentation": "The count of planted units.",
                "unit": "1",
                "source": "dd:summary/planted/equivalent_count",
                "path": "summary/planted/equivalent_count",
                "leaf": "The count of planted units.",
                "ancestor": "summary/planted",
                "enclosing": (
                    "The enclosing structure states that the count is "
                    "expressed as an equivalent-electron count."
                ),
            },
            {
                "id": "planted_equivalent_electron_count",
                "description": "The count of planted units.",
                "documentation": "The count of planted units.",
                "unit": "1",
                "source": "dd:summary/planted/equivalent_electron_count",
                "path": "summary/planted/equivalent_electron_count",
                "leaf": "The count of planted units.",
                "ancestor": "summary/planted/other",
                "enclosing": carrying_basis,
            },
            {
                "id": "planted_plain_count",
                "description": "The count of planted units.",
                "documentation": "The count of planted units.",
                "unit": "1",
                "source": "dd:summary/planted/plain_count",
                "path": "summary/planted/plain_count",
                "leaf": "The count of planted units.",
                "ancestor": "summary/planted/plain",
                "enclosing": "No counting basis is stated anywhere.",
            },
        ]
        standard_names = [
            {
                "id": member["id"],
                "description": member["description"],
                "documentation": member["documentation"],
                "unit": member["unit"],
            }
            for member in family_members + operator_members + ee_members
        ]
        with GraphDatabase.driver("bolt://127.0.0.1:" + str(bolt_port)) as driver:
            client = SessionClient(driver)
            with driver.session() as session:
                session.run(
                    "UNWIND $members AS m "
                    "CREATE (:StandardName {id: m.id, description: m.description, "
                    "documentation: m.documentation, unit: m.unit, "
                    "name_stage: 'accepted', physics_domain: 'edge_plasma_physics'})",
                    members=standard_names,
                )
                session.run(
                    "UNWIND $members AS m "
                    "CREATE (src:StandardNameSource {id: m.source, status: 'active'}) "
                    "WITH src, m "
                    "MATCH (sn:StandardName {id: m.id}) "
                    "CREATE (src)-[:PRODUCED_NAME]->(sn) "
                    "WITH m "
                    "CREATE (leaf:IMASNode {path_lower: m.path, documentation: m.leaf}) "
                    "CREATE (ancestor:IMASNode {path_lower: m.ancestor, documentation: m.enclosing}) "
                    "CREATE (leaf)-[:HAS_PARENT]->(ancestor)",
                    members=ee_members,
                )
            rows = [
                {
                    "id": record["id"],
                    "description": record["description"] or "",
                    "documentation": record["documentation"] or "",
                    "unit": record["unit"] or "",
                    "name_stage": record["name_stage"] or "",
                }
                for record in client.query(
                    "MATCH (sn:StandardName) "
                    "RETURN sn.id AS id, sn.description AS description, "
                    "sn.documentation AS documentation, sn.unit AS unit, "
                    "sn.name_stage AS name_stage ORDER BY sn.id"
                )
            ]
            family = CENSUS.family_census(rows)
            operators = operator_clause(rows)["flux_surface_averaged"]
            electron = equivalent_electron_clause(client, rows)
        not_carrying = {item["name"]: item for item in operators["not_carrying"]}
        census["phases"]["planted"] = {
            "graph": "a disposable Neo4j started, written and removed by this run",
            "family": {
                "members": sorted(
                    row["id"] for row in rows if row["id"].endswith("_ion_density")
                ),
                "divergent_member": "carbon_ion_density",
                "family_count": family["family_count"],
                "divergent_count": family["divergent_count"],
                "divergent_families": sorted(family["divergent_families"]),
                "counts_the_planted_divergence": family["divergent_count"] == 1,
            },
            "operator": {
                "operator": "flux_surface_averaged",
                "population": operators["population"],
                "carrying": operators["carrying_names"],
                "not_carrying": sorted(not_carrying),
                "planted_no_form": "flux_surface_averaged_ion_temperature",
                "planted_variant": "flux_surface_averaged_electron_pressure",
                "reports_no_form": not_carrying.get(
                    "flux_surface_averaged_ion_temperature", {}
                ).get("reason"),
                "reports_variant": not_carrying.get(
                    "flux_surface_averaged_electron_pressure", {}
                ).get("reason"),
                "counts_both": sorted(not_carrying)
                == [
                    "flux_surface_averaged_electron_pressure",
                    "flux_surface_averaged_ion_temperature",
                ],
            },
            "equivalent_electron": {
                "population": electron["population_names"],
                "carrying": electron["carrying_names"],
                "not_carrying": electron["not_carrying_names"],
                "planted_missing_qualifier": "planted_equivalent_count",
                "planted_carrying_control": "planted_equivalent_electron_count",
                "planted_plain_control": "planted_plain_count",
                "carrying_control_basis": carrying_basis,
                "counts_the_planted_carrying_control": electron["carrying_names"]
                == ["planted_equivalent_electron_count"],
                "counts_the_planted_missing_qualifier": electron["not_carrying_names"]
                == ["planted_equivalent_count"],
                "keeps_the_plain_control_out": "planted_plain_count"
                not in electron["population_names"],
                "source_evidence": electron["source_evidence"].get(
                    "planted_equivalent_count"
                ),
            },
        }
        planted = census["phases"]["planted"]
        print(
            "planted: family divergent "
            f"{family['divergent_count']}, operator not carrying "
            f"{sorted(not_carrying)}, ee carrying "
            f"{electron['carrying_names']}, not carrying "
            f"{electron['not_carrying_names']}, population "
            f"{electron['population_names']}",
            flush=True,
        )
        assert planted["family"]["counts_the_planted_divergence"]
        assert planted["operator"]["counts_both"]
        assert planted["equivalent_electron"]["counts_the_planted_carrying_control"]
        assert planted["equivalent_electron"]["counts_the_planted_missing_qualifier"]
        assert planted["equivalent_electron"]["keeps_the_plain_control_out"]
        # Saved only once every control reads as planted, so a run whose
        # control fails leaves the recorded phase untouched rather than
        # replacing it with the reading it just rejected.
        save_census(census)
    finally:
        _stop_neo4j(directory, process)


# ------------------------------------------------------------------- seat phase
def phase_seat() -> None:
    """Re-run the name-definition check over every live name after the writes."""

    import asyncio

    import iter_codex.standard_names.review.name_definition_seat as seat
    from iter_codex.graph.client import GraphClient

    census = load_census()
    with GraphClient() as client:
        rows = CENSUS.live_rows(client)
    recorded: dict[str, dict[str, Any]] = {}
    if SEAT_PARTIAL.exists():
        for line in SEAT_PARTIAL.read_text().splitlines():
            if line.strip():
                verdict = json.loads(line)
                recorded[verdict["name"]] = verdict
    live_ids = {row["id"] for row in rows}
    recorded = {name: verdict for name, verdict in recorded.items() if name in live_ids}
    remaining = [row for row in rows if row["id"] not in recorded]
    print(f"seat: recorded {len(recorded)}, remaining {len(remaining)}", flush=True)
    cost = 0.0
    if remaining:
        items = [
            {
                "id": row["id"],
                "description": row["description"],
                "documentation": row["documentation"],
                "unit": row["unit"],
                "derived_children": row["children"],
            }
            for row in remaining
        ]
        verdicts, cost = asyncio.run(
            seat.judge_name_definitions(
                items, concurrency=12, progress_path=SEAT_PARTIAL
            )
        )
        for verdict in verdicts:
            recorded[verdict["name"]] = verdict
    stage = {row["id"]: row["name_stage"] for row in rows}

    flagged = sorted(
        name for name, verdict in recorded.items() if verdict["verdict"] == "flag"
    )
    unanswered = sorted(
        name for name, verdict in recorded.items() if verdict["verdict"] == "unanswered"
    )
    by_reader_class = collections.Counter(
        recorded[name].get("reader_class") or "no-class-stated" for name in flagged
    )
    earlier_seat = json.loads((HERE / "rewrite-closing-census.json").read_text())[
        "phases"
    ]["seat"]
    earlier_flagged = set(earlier_seat.get("flagged_names") or [])
    rewritten = {
        entry["name"]
        for entry in json.loads((HERE / "live-rewrite-bulk.json").read_text())[
            "before_after"
        ]
        if entry.get("name")
    }
    renamed_successors = {
        (entry.get("live_identity") or entry.get("new_identity") or {}).get("id")
        for entry in json.loads(
            (HERE / "equivalent-electron-renames.json").read_text()
        )["names"]
        if (entry.get("old_identity") or {}).get("id") in rewritten
    }
    renamed_successors.discard(None)
    live_ids = {row["id"] for row in rows}
    live_recorded = rewritten & live_ids
    live_successors = renamed_successors & live_ids
    rewritten_live = live_recorded | live_successors
    family_worked = {
        entry["name"]
        for entry in json.loads((HERE / "family-wording-pass.json").read_text()).get(
            "worked"
        )
        or []
        if entry.get("name")
    }
    refine_document = json.loads((HERE / "held-names-refine-pass.json").read_text())
    refine_ids = {
        entry.get("live_id") or entry.get("name")
        for entry in refine_document.get("names") or []
    } | {
        entry.get("live_id") or entry.get("new")
        for entry in refine_document.get("renames") or []
    }
    refine_ids.discard(None)
    flagged_set = set(flagged)
    newly_flagged = flagged_set - earlier_flagged
    touched = rewritten | family_worked | renamed_successors | refine_ids
    untouched = live_ids - touched
    not_live_rewritten = rewritten - live_ids
    not_live_family = family_worked - live_ids
    not_live = sorted(not_live_rewritten | not_live_family)
    with GraphClient() as client:
        stage_of = {
            record["id"]: record["stage"]
            for record in client.query(
                "UNWIND $ids AS id MATCH (n:StandardName {id:id}) "
                "RETURN n.id AS id, coalesce(n.name_stage,'') AS stage LIMIT 500",
                ids=not_live,
            )
        }
    previous = (
        (census.get("phases", {}).get("live") or {})
        .get("earlier_readings", {})
        .get("seat", {})
    )
    census["phases"]["seat"] = {
        "model": seat.review_model(),
        "prompt": "sn/review_name_definition_system",
        "judged": len(recorded) - len(unanswered),
        "flagged": len(flagged),
        "unanswered": len(unanswered),
        "unanswered_names": unanswered,
        "by_reader_class": dict(sorted(by_reader_class.items())),
        "cost_usd_this_run": round(SEAT_RUN_COST_USD + cost, 4),
        "cost_usd": round(SEAT_RUN_COST_USD + cost, 4),
        "earlier_reading": {
            "judged": 3256,
            "flagged": 817,
            "cost_usd": 8.7992,
            "source": "rewrite-closing-census.json phases.seat, taken before the family re-render and the renames",
            "instrument_differs": (
                "that reading classed its flags as integration, normalisation, "
                "weighting, counting-convention, restriction-to-one-object and "
                "family-of-quantities; the seat's prompt and class set were "
                "rewritten before this run, so the two flag counts come from "
                "different instruments and only each run's own score census is "
                "comparable across them"
            ),
        },
        "earlier_reading_from": previous,
        "flagged_names": flagged,
        "stage_counts": dict(collections.Counter(stage.values())),
        "attribution": {
            "why": (
                "the flag count is only comparable across runs on names neither "
                "write touched, so the delta is read on the rewritten and family "
                "populations and the run-to-run churn is measured on the rest"
            ),
            "earlier_flagged": len(earlier_flagged),
            "still_flagged": len(flagged_set & earlier_flagged),
            "newly_flagged": len(newly_flagged),
            "no_longer_flagged": len(earlier_flagged - flagged_set),
            "first_rewrite_recorded": len(rewritten),
            "first_rewrite_live_under_recorded_identity": len(live_recorded),
            "first_rewrite_renamed_successor_live": len(live_successors),
            "first_rewrite_identity_overlap": sorted(live_recorded & live_successors),
            "first_rewrite_population_live": len(rewritten_live),
            "first_rewrite_not_live": len(not_live_rewritten),
            "first_rewrite_flagged": len(flagged_set & rewritten_live),
            "first_rewrite_unchanged_flagged": len(flagged_set & rewritten & live_ids),
            "first_rewrite_unchanged_flagged_earlier": len(
                earlier_flagged & rewritten & live_ids
            ),
            "first_rewrite_unchanged_flag_delta": len(
                flagged_set & rewritten & live_ids
            )
            - len(earlier_flagged & rewritten & live_ids),
            "first_rewrite_successor_flagged": len(
                flagged_set & renamed_successors & live_ids
            ),
            "refine_pass_names_live": len(refine_ids & live_ids),
            "refine_pass_rewrite_names_live": len(refine_ids & rewritten & live_ids),
            "refine_pass_rewrite_flagged": len(
                flagged_set & refine_ids & rewritten & live_ids
            ),
            "refine_pass_rewrite_flagged_earlier": len(
                earlier_flagged & refine_ids & rewritten & live_ids
            ),
            "rewrite_untouched_by_refine_live": len(
                (rewritten & live_ids) - refine_ids
            ),
            "rewrite_untouched_by_refine_flagged": len(
                flagged_set & (rewritten & live_ids) - refine_ids
            ),
            "rewrite_untouched_by_refine_flagged_earlier": len(
                earlier_flagged & (rewritten & live_ids) - refine_ids
            ),
            "family_worked_recorded": len(family_worked),
            "family_worked_live": len(family_worked & live_ids),
            "family_worked_flagged": len(flagged_set & family_worked & live_ids),
            "family_worked_flagged_earlier": len(
                earlier_flagged & family_worked & live_ids
            ),
            "family_worked_flag_delta": len(flagged_set & family_worked & live_ids)
            - len(earlier_flagged & family_worked & live_ids),
            "not_live_rewritten": len(not_live_rewritten),
            "not_live_family_worked": len(not_live_family),
            "not_live_overlap": sorted(not_live_rewritten & not_live_family),
            "not_live_names": len(not_live),
            "not_live_stage_counts": dict(
                sorted(collections.Counter(stage_of.values()).items())
            ),
            "not_live_stage_source": (
                "one bounded indexed read of the not-live identities at this phase"
            ),
            "untouched_names": len(untouched),
            "untouched_flagged_now": len(flagged_set & untouched),
            "untouched_flagged_before": len(earlier_flagged & untouched),
            "untouched_newly_flagged": len(newly_flagged & untouched),
            "untouched_no_longer_flagged": len(
                (earlier_flagged - flagged_set) & untouched
            ),
            "successor_identities_existed_before": (
                "not comparable: a rename successor is a new identity, so the "
                "earlier reading judged its predecessor rather than it"
            ),
        },
    }
    census["phases"]["spend"] = spend_clause(census)
    save_census(census)
    print(
        "seat judged "
        f"{len(recorded) - len(unanswered)} flagged {len(flagged)} unanswered "
        f"{len(unanswered)} cost {cost:.4f}",
        flush=True,
    )


# ----------------------------------------------------------------- figure phase
COLOURS = {
    "after": "#2e8b57",
    "before": "#929292",
    "limit": "#b3261e",
    "neutral": "#4a4a4a",
}


def _plot_style(plt) -> dict[str, str]:
    try:
        plt.style.use("data-ink")
    except OSError:
        plt.rcParams.update(
            {
                "axes.spines.top": False,
                "axes.spines.right": False,
                "axes.grid": False,
                "axes.labelsize": 16,
                "xtick.labelsize": 14,
                "ytick.labelsize": 14,
                "legend.fontsize": 14,
                "font.size": 14,
            }
        )
    return COLOURS


def _save_checked(fig, path: Path, plt) -> None:
    """Draw, check every text artist, and only then write the figure.

    Refuses to write a figure whose text leaves the canvas or whose text
    artists overlap, naming the offenders, so a clipped or collided label is a
    failed save rather than a figure a reader has to notice.
    """

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    canvas = fig.bbox
    texts = [
        artist
        for artist in fig.findobj(match=plt.Text)
        if artist.get_visible() and artist.get_text().strip()
    ]
    outside = []
    for artist in texts:
        box = artist.get_window_extent(renderer=renderer)
        if (
            box.x0 < canvas.x0 - 1
            or box.y0 < canvas.y0 - 1
            or box.x1 > canvas.x1 + 1
            or box.y1 > canvas.y1 + 1
        ):
            outside.append(artist.get_text())
    overlaps = []
    for index, first in enumerate(texts):
        box_a = first.get_window_extent(renderer=renderer)
        for second in texts[index + 1 :]:
            box_b = second.get_window_extent(renderer=renderer)
            if box_a.overlaps(box_b):
                overlaps.append((first.get_text(), second.get_text()))
    if outside or overlaps:
        listed = []
        for index, artist in enumerate(texts):
            box = artist.get_window_extent(renderer=renderer)
            listed.append(
                (
                    index,
                    artist.get_text(),
                    tuple(round(v, 3) for v in artist.axes.get_position().bounds)
                    if artist.axes
                    else "figure",
                    round(box.x0),
                    round(box.y0),
                    round(box.x1),
                    round(box.y1),
                )
            )
        raise RuntimeError(
            f"refusing to write {path}: text outside the canvas {outside!r}; "
            f"overlapping text {overlaps!r}; text index/box {listed!r}"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="svg")


def phase_figure() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    census = load_census()
    live = census["phases"]["live"]
    colours = _plot_style(plt)
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.2))
    ax_ops, ax_fam, ax_ee = axes[0]
    ax_pop, ax_units, ax_spend = axes[1]

    # (a) operator sentence, after against the derived before reading.
    operators = live["operators"]
    labels = [op.replace("_", " ") for op in operators]
    after = [entry["canonical_carrying"] or 0 for entry in operators.values()]
    before = [
        (entry.get("after_first_rewrite") or {}).get("canonical_carrying") or 0
        for entry in operators.values()
    ]
    population = [entry["population"] for entry in operators.values()]
    y = list(range(len(labels)))
    ax_ops.barh(
        [v + 0.19 for v in y], after, height=0.36, color=colours["after"], zorder=2
    )
    ax_ops.barh(
        [v - 0.19 for v in y], before, height=0.36, color=colours["before"], zorder=1
    )
    ax_ops.scatter(
        population,
        y,
        marker="|",
        s=220,
        color=colours["neutral"],
        zorder=3,
    )
    ax_ops.set_yticks(y)
    ax_ops.set_yticklabels(labels)
    ax_ops.invert_yaxis()
    ax_ops.set_xlabel("names carrying the sentence [count]")
    ax_ops.set_xlim(0, max(population + [1]) * 1.45)
    ax_ops.set_xticks(list(range(0, int(max(population) * 1.45) + 1, 25)))
    for row, value, total in zip(y, after, population, strict=True):
        ax_ops.text(
            max(population) * 1.04,
            row + 0.19,
            f"{value} of {total}",
            va="center",
            fontsize=11,
            color=colours["after"],
        )

    # (b) family members carrying their own sentence.
    families = live["families"]["families"]
    keys = sorted(families)
    fam_carry = [families[key]["carrying_sentence"] for key in keys]
    fam_total = [families[key]["member_count"] for key in keys]
    fam_left = [
        total - carry for total, carry in zip(fam_total, fam_carry, strict=True)
    ]
    x = list(range(len(keys)))
    ax_fam.bar(x, fam_carry, width=0.62, color=colours["after"], zorder=2)
    ax_fam.bar(
        x,
        fam_left,
        width=0.62,
        bottom=fam_carry,
        color=colours["limit"],
        zorder=1,
    )
    ax_fam.set_xticks([])
    ax_fam.set_ylim(0, max(fam_total) * 1.45)
    ax_fam.set_yticks(list(range(0, int(max(fam_total) * 1.45) + 1, 5)))
    ax_fam.set_ylabel("family members [count]")
    ax_fam.set_xlabel("23 species families")
    ax_fam.text(
        0.02,
        0.92,
        f"{live['families']['members_carrying_the_sentence']} of "
        f"{live['families']['member_count']} members carry their sentence",
        transform=ax_fam.transAxes,
        fontsize=11,
        color=colours["neutral"],
    )
    ax_fam.text(
        0.02,
        0.84,
        f"{live['families']['families_at_one_wording']} of "
        f"{live['families']['family_count']} families at one wording",
        transform=ax_fam.transAxes,
        fontsize=11,
        color=colours["after"],
    )

    # (c) equivalent-electron population.
    electron = live["equivalent_electron"]
    ee_values = [electron["carrying"], electron["not_carrying"]]
    ax_ee.bar(
        x=[0.0], height=[ee_values[0]], width=0.5, color=colours["after"], zorder=2
    )
    ax_ee.bar(
        x=[0.0],
        height=[ee_values[1]],
        bottom=[ee_values[0]],
        width=0.5,
        color=colours["limit"],
        zorder=1,
    )
    ax_ee.set_xlim(-0.6, 0.6)
    ax_ee.set_xticks([0.0])
    ax_ee.set_xticklabels(["equivalent-electron\npopulation"])
    ax_ee.set_ylabel("names [count]")
    ax_ee.text(
        0.0,
        ee_values[0] / 2.0,
        f"{ee_values[0]} carry",
        ha="center",
        va="center",
        fontsize=12,
        color="white",
    )
    ax_ee.text(
        0.0,
        ee_values[0] + ee_values[1] / 2.0,
        f"{ee_values[1]} do not",
        ha="center",
        va="center",
        fontsize=12,
        color="white",
    )
    ax_ee.set_ylim(0, electron["population"] * 1.18)
    ax_ee.set_yticks(list(range(0, int(electron["population"] * 1.18) + 1, 20)))
    ax_ee.text(
        0.02,
        0.92,
        f"population {electron['population']}",
        transform=ax_ee.transAxes,
        fontsize=11,
        color=colours["neutral"],
    )

    # (d) the ruled population statement, family by family.
    pop = live["population"]["families"]
    pop_keys = sorted(pop)
    pop_carry = [pop[key]["carrying"] for key in pop_keys]
    pop_left = [pop[key]["member_count"] - pop[key]["carrying"] for key in pop_keys]
    px = list(range(len(pop_keys)))
    ax_pop.bar(px, pop_carry, width=0.62, color=colours["after"], zorder=2)
    ax_pop.bar(
        px, pop_left, width=0.62, bottom=pop_carry, color=colours["limit"], zorder=1
    )
    ax_pop.set_xticks([])
    ax_pop.set_ylim(0, max(pop_carry) * 1.45)
    ax_pop.set_yticks(list(range(0, int(max(pop_carry) * 1.45) + 1, 5)))
    ax_pop.set_xlabel(f"{len(pop_keys)} density families")
    ax_pop.set_ylabel("names [count]")
    ax_pop.text(
        0.02,
        0.92,
        f"{live['population']['carrying']} of "
        f"{live['population']['member_count']} write the ruled statement",
        transform=ax_pop.transAxes,
        fontsize=11,
        color=colours["neutral"],
    )

    # (e) documentation score of the rewritten names.
    scores = live["scores"]
    breakdown = live["score_breakdown"]
    held = breakdown["strictly_below_count"] + breakdown["no_documentation_score_count"]
    passing = scores["rewritten_names"] - held
    ax_units.bar([0.0], [passing], width=0.5, color=colours["after"], zorder=2)
    ax_units.bar(
        [0.0], [held], bottom=[passing], width=0.5, color=colours["limit"], zorder=1
    )
    ax_units.set_xlim(-0.6, 0.6)
    ax_units.set_xticks([0.0])
    ax_units.set_xticklabels([f"rewritten names\nagainst {scores['threshold']:.2f}"])
    ax_units.set_ylabel("names [count]")
    ax_units.set_ylim(0, scores["rewritten_names"] * 1.18)
    ax_units.set_yticks(list(range(0, int(scores["rewritten_names"] * 1.18) + 1, 100)))
    ax_units.text(
        0.0,
        passing / 2.0,
        f"{passing} pass",
        ha="center",
        va="center",
        fontsize=12,
        color="white",
    )
    ax_units.text(
        0.0,
        (passing + held) * 1.08,
        f"{held} held",
        ha="center",
        va="bottom",
        fontsize=12,
        color=colours["limit"],
    )

    # (f) spend against the section ceiling.
    spend = census["phases"]["spend"]
    ax_spend.barh(
        [0.0], [spend["total_usd"]], height=0.5, color=colours["after"], zorder=2
    )
    ax_spend.axvline(
        spend["section_ceiling_usd"],
        color=colours["limit"],
        linestyle=":",
        linewidth=1.2,
        zorder=3,
    )
    ax_spend.set_yticks([0.0])
    ax_spend.set_yticklabels(["section spend"])
    ax_spend.set_xlabel("spend [USD]")
    ax_spend.set_xlim(0, max(spend["total_usd"], spend["section_ceiling_usd"]) * 1.2)
    ax_spend.set_xticks(
        list(
            range(
                0,
                int(max(spend["total_usd"], spend["section_ceiling_usd"]) * 1.2) + 1,
                50,
            )
        )
    )
    ax_spend.set_ylim(-0.6, 0.8)
    ax_spend.text(
        spend["total_usd"] * 0.5,
        0.0,
        f"USD {spend['total_usd']:.2f} of {spend['section_ceiling_usd']:.0f}",
        ha="center",
        va="center",
        fontsize=12,
        color="white",
    )
    ax_spend.text(
        spend["section_ceiling_usd"],
        0.38,
        f"ceiling {spend['section_ceiling_usd']:.0f}",
        ha="center",
        va="bottom",
        fontsize=11,
        color=colours["limit"],
    )

    handles = [
        plt.Rectangle((0, 0), 1, 1, color=colours["after"]),
        plt.Rectangle((0, 0), 1, 1, color=colours["before"]),
        plt.Rectangle((0, 0), 1, 1, color=colours["limit"]),
    ]
    fig.legend(
        handles,
        [
            "carrying the settled wording",
            "before the rewrite",
            "not carrying, or over a limit",
        ],
        loc="upper center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 0.985),
    )
    fig.tight_layout(rect=(0, 0, 1, 0.90), h_pad=3.0, w_pad=2.5)
    _save_checked(fig, FIGURE, plt)
    plt.close(fig)
    census["phases"]["figure"] = {
        "path": str(FIGURE.relative_to(REPO)),
        "operator_carrying": {
            op: entry["canonical_carrying"] for op, entry in operators.items()
        },
        "operator_before": {
            op: (entry.get("after_first_rewrite") or {}).get("canonical_carrying")
            for op, entry in operators.items()
        },
        "family_members_carrying": live["families"]["members_carrying_the_sentence"],
        "family_member_count": live["families"]["member_count"],
        "ee_population": electron["population"],
        "ee_carrying": electron["carrying"],
        "ee_not_carrying": electron["not_carrying"],
        "population_carrying": live["population"]["carrying"],
        "population_member_count": live["population"]["member_count"],
        "rewritten_held": held,
        "spend_usd": spend["total_usd"],
    }
    save_census(census)
    print("figure written:", FIGURE, flush=True)


PHASES = {
    "live": phase_live,
    "planted": phase_planted,
    "figure": phase_figure,
    "seat": phase_seat,
}

#: Cheap evidence first, the paid seat last, so a run cut short keeps the
#: clauses that cost nothing to measure.
ORDER = ("live", "planted", "figure", "seat")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=tuple(ORDER) + ("all",), default="all")
    args = parser.parse_args(argv)
    names = ORDER if args.phase == "all" else (args.phase,)
    failed = []
    for name in names:
        print(f"=== phase {name}", flush=True)
        try:
            PHASES[name]()
        except Exception:
            traceback.print_exc()
            failed.append(name)
            print(f"=== phase {name} FAILED", flush=True)
            continue
        print(f"=== phase {name} done", flush=True)
    if failed:
        print("failed phases:", ", ".join(failed), flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
