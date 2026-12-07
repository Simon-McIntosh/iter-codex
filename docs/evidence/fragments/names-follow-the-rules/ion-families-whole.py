"""Measure the ion families before and after this node's family renames.

Reads the repair pass's family audit and repair record, the live population before this
node's writes (a snapshot taken immediately before the first rename) and the
live graph after them, and writes the record the plan section cites:

* every density/velocity member of every species family, before and after;
* which families are now whole and which keep a blocking member, with the
  reason the blocking member's ion spelling did not move;
* the identity resolution of every name that was live before the repair pass;
* the source-path coverage the identity restoration delivers;
* the negative control: every member this node did not rename keeps its
  spelling.

A family is the set of names whose grammar physical base is a number density
or a particle velocity and whose spelling names the species (the selection
the repair pass's audit records), plus every name that embeds the species as a bare
``<species>_density`` or ``<species>_velocity`` inside a longer name (a ratio
member), because that is the spelling the ruling is written against.

A family is *whole* when no member keeps the bare spelling. A family with a
remaining bare member is *blocked*; its blocking members are the bare members
the repair pass's record shows were refused at the pre-read, refused as a duplicate
of a live name, or — for a source-less pending candidate — refused by the
sanctioned edit path because there is no identity to rename.

Usage::

    python ion-families-whole.py --before <before.json> \
        --readings-before <readings-before.json> --out <record.json>

``--before-all`` and ``--after-all`` read whole-node snapshots, so the population before the
repair pass is measured where an identity is no longer live, and
``--successor-cache`` reuses a previously recorded successor resolution
instead of querying the graph again.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from imas_standard_names.grammar import parse_standard_name

from iter_codex.graph import GraphClient
from iter_codex.standard_names.domain_audit import LIVE_NAME_STAGES
from iter_codex.standard_names.name_reading import rules_version

FAMILY_SPECIES_FALLBACK = (
    "argon",
    "carbon",
    "iron",
    "krypton",
    "nitrogen",
    "oxygen",
    "tungsten",
)
NUMBER_BASES = frozenset({"density", "velocity"})

# The repair pass's refusal categories that leave a member's spelling where it was.
BLOCKING_PREREAD_CATEGORIES = frozenset({"preread_refused", "duplicate_of_live_name"})

# The sanctioned edit path's answer for a name no source produced.
NO_IDENTITY_REFUSAL = (
    "name_stage='pending' and no live source — not eligible for rename "
    "(nothing produced this name, so there is no identity to rename)"
)


def _species_tokens(families: list[dict]) -> list[str]:
    species = {str(family["species"]) for family in families}
    species.update(FAMILY_SPECIES_FALLBACK)
    return sorted(species, key=len, reverse=True)


def _species_of(name: str, tokens: list[str]) -> str | None:
    for token in tokens:
        if re.search(rf"(^|_){re.escape(token)}(_|$)", name):
            return token
    return None


def _physical_base(name: str) -> str | None:
    try:
        parsed = parse_standard_name(name)
    except Exception:
        return None
    base = getattr(parsed, "physical_base", None)
    return str(base) if base else None


def _carries_ion(name: str, species: str) -> bool:
    return bool(re.search(rf"(^|_){re.escape(species)}_ion(_|$)", name))


def _embeds_bare(name: str, species: str) -> bool:
    return bool(
        re.search(rf"(^|_){re.escape(species)}_(?:density|velocity)(?:_|$)", name)
    ) and not _carries_ion(name, species)


def _live_snapshot(client: GraphClient) -> dict[str, dict]:
    rows = client.query(
        "MATCH (n:StandardName) WHERE n.name_stage IN $stages "
        "RETURN n.id AS id, n.name_stage AS stage, n.source_paths AS sp "
        "ORDER BY n.id",
        stages=sorted(LIVE_NAME_STAGES),
    )
    return {row["id"]: row for row in rows}


def _snapshot_from(path: Path, *, live_only: bool = True) -> dict[str, dict]:
    rows = json.loads(path.read_text())["names"]
    return {
        row["id"]: {"id": row["id"], "stage": row["st"], "sp": row["sp"]}
        for row in rows
        if not live_only or row["st"] in LIVE_NAME_STAGES
    }


def _family_membership(name: str, tokens: list[str]) -> str | None:
    """The species family *name* belongs to, or None if it belongs to none."""
    species = _species_of(name, tokens)
    if species is None:
        return None
    if _physical_base(name) in NUMBER_BASES or _embeds_bare(name, species):
        return species
    return None


def _live_successors(client: GraphClient, start: str) -> list[dict]:
    """Live identities reachable up the successor chain from *start*."""
    rows = client.query(
        "MATCH (s:StandardName)-[:REFINED_FROM*1..6]->(p:StandardName {id: $start}) "
        "WHERE s.name_stage IN $stages "
        "RETURN DISTINCT s.id AS id, s.name_stage AS stage, s.source_paths AS sp "
        "ORDER BY s.id",
        start=start,
        stages=sorted(LIVE_NAME_STAGES),
    )
    return [
        {"id": r["id"], "stage": r["stage"], "sources": _real_sources(r["sp"])}
        for r in rows
    ]


def _real_sources(sources: list[str] | None) -> list[str]:
    return [s for s in (sources or []) if not str(s).startswith("derived:")]


def _blocking_records(repair_record: dict) -> dict[str, dict]:
    """The repair pass's refusal for each member, keyed by the member's spelling."""
    out: dict[str, dict] = {}
    for entry in repair_record["repairs"]["repairs"]:
        if entry.get("category") in BLOCKING_PREREAD_CATEGORIES:
            out[entry["from"]] = {
                "reason": entry.get("outcome_reason") or "",
                "category": entry["category"],
                "preread": entry.get("preread"),
            }
    return out


def measure(
    before_path: Path,
    readings_before: Path,
    before_all_path: Path | None = None,
    after_all_path: Path | None = None,
    successor_cache_path: Path | None = None,
) -> dict:
    here = Path(__file__).parent
    before = json.loads(before_path.read_text())
    before_live = {row["id"]: row for row in before["names"]}
    # The all-node snapshot also carries names that are no longer live, so the
    # population before the repair pass is measured in full rather than only where the identity
    # is still live.
    before_all = (
        _snapshot_from(before_all_path, live_only=False)
        if before_all_path
        else dict(before_live)
    )
    readings = json.loads(readings_before.read_text())
    pre_pass_names = [row["name"] for row in readings["rows"]]
    repair_record = json.loads((here / "catalog-pass.json").read_text())
    tokens = _species_tokens(repair_record["family_audit"]["families"])
    refusals = _blocking_records(repair_record)

    client = None if after_all_path else GraphClient()
    after_live = (
        _snapshot_from(after_all_path) if after_all_path else _live_snapshot(client)
    )
    cache = (
        json.loads(successor_cache_path.read_text()) if successor_cache_path else None
    )

    def successors(name: str) -> list[dict]:
        if cache is not None:
            return cache.get(name, [])
        return _live_successors(client, name)

    def classify(live: dict[str, dict]) -> dict[str, dict]:
        out: dict[str, dict] = {}
        for name, row in live.items():
            species = _species_of(name, tokens)
            if species is None:
                continue
            entry = out.setdefault(
                species,
                {"members": [], "bare": [], "embedded_bare": [], "stages": {}},
            )
            entry["stages"][name] = row["stage"]
            base = _physical_base(name)
            if base in NUMBER_BASES:
                entry["members"].append(name)
                if not _carries_ion(name, species):
                    entry["bare"].append(name)
            elif _embeds_bare(name, species):
                entry["embedded_bare"].append(name)
        return out

    before_fam = classify(before_live)
    after_fam = classify(after_live)
    species_all = sorted(set(before_fam) | set(after_fam))

    # Names this node renamed or lost: every before-live name absent after, with
    # the live identity the successor chain resolves it to. A rename keeps one
    # or more live successors (the parent and its operator-derived child); a
    # lost identity resolves to none.
    changed = []
    for name in sorted(before_live):
        if name in after_live:
            continue
        changed.append(
            {
                "before": name,
                "live_successors": successors(name),
                "sources_before": _real_sources(before_live[name].get("sp")),
            }
        )

    families = []
    for species in species_all:
        old = before_fam.get(species, {"members": [], "bare": [], "embedded_bare": []})
        new = after_fam.get(species, {"members": [], "bare": [], "embedded_bare": []})
        bare_before = sorted(old["bare"] + old.get("embedded_bare", []))
        bare_after = sorted(new["bare"] + new.get("embedded_bare", []))
        blocking = []
        for member in bare_after:
            stage = new["stages"].get(member)
            if member in refusals:
                rec = refusals[member]
                blocking.append(
                    {
                        "member": member,
                        "blocked_by": rec["category"],
                        "reason": rec["reason"],
                        "preread": rec["preread"],
                    }
                )
            elif stage == "pending":
                blocking.append(
                    {
                        "member": member,
                        "blocked_by": "no_identity_to_rename",
                        "reason": NO_IDENTITY_REFUSAL,
                    }
                )
        families.append(
            {
                "species": species,
                "members_before": sorted(old["members"]),
                "members_after": sorted(new["members"]),
                "bare_before": bare_before,
                "bare_after": bare_after,
                "bare_number_base_after": sorted(new["bare"]),
                "whole": not bare_after,
                "blocking_members": blocking,
                "renamed_this_node": sorted(set(old["members"]) - set(new["members"])),
            }
        )

    # Every member of a family that cannot move joins the population a later
    # settlement decides, so the handoff is one explicit list rather than a
    # re-derivation from the families above.
    blocked_families = [f for f in families if not f["whole"]]
    settlement = []
    for family in blocked_families:
        stages = after_fam[family["species"]]["stages"]
        blocking_names = {m["member"] for m in family["blocking_members"]}
        # A blocking member can also be a ratio that embeds a bare spelling,
        # which the number-base member list does not carry.
        names = sorted(set(family["members_after"]) | set(family["bare_after"]))
        for member in names:
            settlement.append(
                {
                    "species": family["species"],
                    "name": member,
                    "stage": stages.get(member),
                    "blocking_member": member in blocking_names,
                    "sources": _real_sources(after_live[member].get("sp")),
                }
            )

    # The three names the repair pass lost: each must resolve to a live identity, accepted,
    # with its sources attached.
    lost = [
        "effective_neutral_diffusivity",
        "neutral_source_rate",
        (
            "ratio_of_volume_averaged_hydrogen_density_to_volume_averaged_"
            "total_hydrogenic_density"
        ),
    ]
    identity_resolution = []
    for name in pre_pass_names:
        if name in after_live:
            identity_resolution.append(
                {
                    "name": name,
                    "live": [
                        {
                            "id": name,
                            "stage": after_live[name]["stage"],
                            "sources": _real_sources(after_live[name].get("sp")),
                        }
                    ],
                }
            )
        else:
            identity_resolution.append({"name": name, "live": successors(name)})
    unresolved = [row["name"] for row in identity_resolution if not row["live"]]
    lost_report = []
    for name in lost:
        row = next(r for r in identity_resolution if r["name"] == name)
        lost_report.append(
            {
                "lost_name": name,
                "live_identities": row["live"],
                "restored": len(row["live"]) == 1
                and row["live"][0]["stage"] == "accepted",
            }
        )

    # Source coverage: every real source path the population carried before the must
    # still be attached to a live name.
    pre_pass_sources: set[str] = set()
    for name in pre_pass_names:
        row = before_all.get(name)
        if row:
            pre_pass_sources.update(_real_sources(row.get("sp")))
    live_source_set: set[str] = set()
    for row in after_live.values():
        live_source_set.update(_real_sources(row.get("sp")))
    missing_sources = sorted(pre_pass_sources - live_source_set)

    # An identity this node and the repair pass inherited with no source on the snapshot kept
    # its sources where the rename put them: on its live successor. Count that
    # separately, so a name with no observable source is never read as a name
    # whose sources were dropped.
    resolved = {row["name"]: row["live"] for row in identity_resolution}
    sourceless = [
        name
        for name in pre_pass_names
        if not _real_sources((before_all.get(name) or {}).get("sp"))
    ]
    moved_with_sources = [
        name
        for name in sourceless
        if any(live["sources"] for live in resolved.get(name, []))
    ]

    # Negative control measured against the pre-pass record rather than against
    # the members that happen to survive both snapshots: every family member the
    # pre-pass record carries is either still live under the same spelling, or
    # resolved by the record to a live successor. A member that is neither is an
    # unreconciled loss, which is the outcome this control exists to catch.
    pre_pass_members = sorted(
        name for name in pre_pass_names if _family_membership(name, tokens)
    )
    untouched = []
    for member in pre_pass_members:
        still_live = member in after_live
        untouched.append(
            {
                "species": _family_membership(member, tokens),
                "name": member,
                "before_stage": (before_all.get(member) or {}).get("stage"),
                "after_stage": after_live[member]["stage"] if still_live else None,
                "unchanged": still_live,
                "live_successors": [] if still_live else resolved.get(member, []),
            }
        )
    unaccounted = [
        row["name"]
        for row in untouched
        if not row["unchanged"] and not row["live_successors"]
    ]

    return {
        "node": "names-follow-the-rules-s10",
        "plan_section": "s10",
        "rules_version": rules_version(),
        "population": {
            "pre_pass_live_names": len(pre_pass_names),
            "before_live_names": len(before_live),
            "after_live_names": len(after_live),
        },
        "family_definitions": {
            "selection": (
                "grammar physical base density or velocity, or a bare "
                "species_density / species_velocity embedded in a longer name"
            ),
            "number_bases": sorted(NUMBER_BASES),
        },
        "families": families,
        "families_whole": [f["species"] for f in families if f["whole"]],
        "families_blocked": [f["species"] for f in families if not f["whole"]],
        "settlement_population": {
            "families": [f["species"] for f in blocked_families],
            "members": settlement,
        },
        "changed": changed,
        "lost_identities": lost_report,
        "pre_pass_identity_resolution": identity_resolution,
        "pre_pass_unresolved": unresolved,
        "source_coverage": {
            "pre_pass_names": len(pre_pass_names),
            "pre_pass_names_with_sources": sum(
                1
                for name in pre_pass_names
                if before_all.get(name) and _real_sources(before_all[name].get("sp"))
            ),
            "pre_pass_names_without_observed_sources": len(sourceless),
            "sourceless_renamed_identities_whose_successor_carries_sources": len(
                moved_with_sources
            ),
            "sourceless_names_resolving_to_a_live_identity": sum(
                1 for name in sourceless if resolved.get(name)
            ),
            "pre_pass_source_paths": len(pre_pass_sources),
            "live_source_paths_after": len(live_source_set),
            "missing_source_paths": missing_sources,
            "every_pre_pass_source_path_is_live": not missing_sources,
            "every_sourceless_name_resolves_to_a_live_identity": all(
                resolved.get(name) for name in sourceless
            ),
        },
        "negative_control": {
            "measured_against": (
                "every family member of the pre-pass record, not only the "
                "members present in both snapshots"
            ),
            "pre_pass_members": len(untouched),
            "members_unchanged": sum(1 for row in untouched if row["unchanged"]),
            "members_renamed_with_a_live_successor": sum(
                1 for row in untouched if row["live_successors"]
            ),
            "unaccounted_members": unaccounted,
            "every_pre_pass_member_accounted_for": not unaccounted,
            "members": untouched,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--readings-before", type=Path, required=True)
    parser.add_argument("--before-all", type=Path)
    parser.add_argument("--after-all", type=Path)
    parser.add_argument("--successor-cache", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    record = measure(
        args.before,
        args.readings_before,
        args.before_all,
        args.after_all,
        args.successor_cache,
    )
    args.out.write_text(json.dumps(record, indent=1) + "\n")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
