"""The closing census counts a family member that leaves its family's wording."""

import importlib.util
from pathlib import Path

from iter_codex.standard_names.docs_gates import species_family_description

CENSUS = (
    Path(__file__).resolve().parents[2]
    / "docs"
    / "evidence"
    / "fragments"
    / "sn-definitions-by-construction"
    / "rewrite-closing-census.py"
)


def load_census():
    spec = importlib.util.spec_from_file_location("family_wording_census", CENSUS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def family_rows(names):
    return [
        {
            "id": name,
            "description": species_family_description(name),
            "unit": "m^-3",
        }
        for name in names
    ]


MEMBERS = ["argon_ion_density", "neon_ion_density", "carbon_ion_density"]


def test_a_family_carrying_its_own_wording_reads_at_one_wording():
    census = load_census()

    census_read = census.family_census(family_rows(MEMBERS))

    assert "<X>_ion_density" in census_read["one_wording_families"]
    assert census_read["one_wording_count"] == 1
    assert census_read["divergent_count"] == 0


def test_a_member_leaving_its_family_wording_is_counted_and_named():
    census = load_census()
    rows = family_rows(MEMBERS)
    rows[2]["description"] = "Number density of carbon ions in the scrape-off layer."

    census_read = census.family_census(rows)

    assert census_read["one_wording_count"] == 0
    assert census_read["divergent_count"] == 1
    divergent = census_read["divergent_families"]["<X>_ion_density"]
    assert divergent["template_count"] == 2
    assert "carbon_ion_density" in divergent["names"]
