"""Read saved graph observations and reader receipts into a repair evidence record.

This instrument performs no graph write and makes no model call. Chemical labels
come from DD path segments; positions and totals are excluded from that set.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
TARGETS = {
    "methane": "methane_carbon_13_prefill_equivalent_electron_count",
    "vibrational": "ion_state_vibrational_level",
    "torque": "toroidal_total_torque",
}
CONTAINERS = {
    "gas_injection_prefill",
    "gas_injection_accumulated",
    "gas_injection_rates",
    "fuelling",
    "fueling",
    "composition",
}
NON_SPECIES = {"top", "bottom", "midplane", "total"}


def load(path: Path):
    return json.loads(path.read_text())


def species_labels(population):
    """The explicit chemical segments present in the DD's species containers."""
    return sorted(
        {
            parts[2]
            for row in population
            for path in row["sources"]
            if len(parts := path.split("/")) > 3
            and parts[0] == "summary"
            and parts[1] in CONTAINERS
            and parts[2] not in NON_SPECIES
        },
        key=lambda text: (-len(text), text),
    )


def mixed_species(row, labels):
    """Find same-shaped DD paths that differ at an explicit chemical segment."""
    groups = defaultdict(list)
    for path in row["sources"]:
        parts = path.split("/")
        for index, token in enumerate(parts):
            if token in labels:
                pattern = "/".join(parts[:index] + ["*"] + parts[index + 1 :])
                groups[pattern].append({"species": token, "path": path})
    name = "_" + row["id"] + "_"
    named = []
    for label in labels:
        spelling = label
        if label.endswith("_deuterated"):
            spelling = "deuterated_" + label.removesuffix("_deuterated")
        token = "_" + spelling + "_"
        if token in name:
            named.append(label)
            name = name.replace(token, "_")
    mismatches = [
        {"pattern": pattern, "sources": paths}
        for pattern, paths in sorted(groups.items())
        if len({path["species"] for path in paths}) > 1
    ]
    if mismatches and len(named) <= 1:
        return {**row, "species_named": named, "mismatches": mismatches}
    return None


def reader_rows(reading: Path):
    labels = load(reading / "pilot-repeated-labels.json")["labels"]
    files = sorted(reading.glob("pilot-repeated-verdicts-*.json"))
    readers = [load(path) for path in files]
    assert len(readers) == 2
    indexed = [{row["id"]: row for row in reader["items"]} for reader in readers]
    singles, plants = [], []
    for item, label in labels.items():
        flags = [data[item]["verdict"] == "defective" for data in indexed]
        if label["kind"] == "sample" and sum(flags) == 1:
            destination = singles
        elif label["label"] == "sound" and any(flags):
            destination = plants
        else:
            continue
        for reader, data, flag in zip(readers, indexed, flags, strict=True):
            if flag:
                destination.append(
                    {
                        "id": item,
                        "name": label["name"],
                        "reader": reader["model"],
                        "class": data[item]["class"],
                        "reason": data[item]["reason"],
                    }
                )
    assert len(singles) == 8
    assert len({row["id"] for row in plants}) == 4
    return {"single_reader_flags": singles, "flagged_sound_plants": plants}


def methane_trace(before):
    selected = [
        entry["change"]
        for entry in before["changes"]
        if entry["change"].get("operation")
        in {
            "backfill_refine",
            "repair_semantic_source_binding",
            "source_migration_manifest",
            "human_edit",
        }
        and "methane" in str(entry)
    ]
    sources = sorted(
        [
            "dd:summary/gas_injection_prefill/methane/value",
            "dd:summary/gas_injection_prefill/methane_carbon_13/value",
        ]
    )
    payload = {
        "expected_current_bindings": dict.fromkeys(
            sources, "methane_carbon_13_prefill_count"
        ),
        "new_name": TARGETS["methane"],
        "old_name": "methane_carbon_13_prefill_count",
        "operation": "human_edit",
        "source_ids": sources,
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    migration = [
        row for row in selected if row["operation"] == "source_migration_manifest"
    ]
    assert len(migration) == 1 and migration[0]["reason"] == digest
    return {
        "stage_binding_current_identity": "human_edit source migration during the December rename",
        "binding_record": migration[0],
        "reconstructed_manifest": payload,
        "reconstructed_sha256": digest,
        "digest_matches_record": True,
        "earlier_history": selected,
        "limit": "The July backfill records refinement from prefill_gas_count to the carbon-13 predecessor. August reconciliation explicitly retained its already-existing ordinary-methane edge. The original June attach/refine event is not preserved as an attributable ledger row; the exact first writer is unknown. The December rename's exact two-source migration is independently verified by its manifest digest.",
    }


def review_trace(before, name):
    candidates = [
        row["review"]
        for row in before["reviews"]
        if row["id"] == name and row["review"].get("review_axis") == "docs"
    ]
    result = []
    for review in candidates:
        comments = json.loads(review.get("comments") or "{}")
        if comments.get("route") != "accept":
            continue
        result.append(
            {
                "id": review["id"],
                "reviewed_at": review.get("reviewed_at"),
                "model": review.get("llm_model"),
                "route": comments.get("route"),
                "failed_checks": comments.get("failed_checks"),
                "dimension_scores": comments.get("dimension_scores"),
                "answers": json.loads(review.get("judge_answers_json") or "{}"),
            }
        )
    return result


def table(headers, rows):
    def cell(value):
        return html.escape(str(value)).replace("\n", "<br>")

    return (
        "<table><thead><tr>"
        + "".join(f"<th>{cell(h)}</th>" for h in headers)
        + "</tr></thead><tbody>"
        + "".join(
            "<tr>" + "".join(f"<td>{cell(v)}</td>" for v in row) + "</tr>"
            for row in rows
        )
        + "</tbody></table>\n"
    )


def page(record):
    text = "<h2>Repairing three accepted names and measuring recurrence</h2>\n"
    text += (
        "<p><strong>"
        + html.escape(record["completion"]["status"])
        + ".</strong> "
        + html.escape(record["completion"]["reason"])
        + "</p>\n"
    )
    text += f"<p>Repair checkpoints: {html.escape(', '.join(record['checkpoints']))}. The baseline contains {record['mixed_species']['accepted_before']} accepted names. Records below distinguish a seat disagreement from a confirmed defect; the unadjudicated names were read only.</p>\n"
    for key, repair in record["repairs"].items():
        before, after = repair["before"], repair["after"]
        text += f"<h3>{html.escape(before['id'])}</h3>\n"
        text += table(
            ["field", "before", "after"],
            [
                ("identity", before["id"], after["id"] if after else "pending"),
                (
                    "source paths",
                    "\n".join(s["path"] for s in before["sources"] if s["path"]),
                    "\n".join(s["path"] for s in after["sources"] if s["path"])
                    if after
                    else "pending",
                ),
                (
                    "domain",
                    before["physics_domain"],
                    after["physics_domain"] if after else "pending",
                ),
                (
                    "name / documentation stage",
                    before["name_stage"] + " / " + before["docs_stage"],
                    after["name_stage"] + " / " + after["docs_stage"]
                    if after
                    else "pending",
                ),
                (
                    "description",
                    before["description"],
                    after["description"] if after else "pending",
                ),
                (
                    "relevant documentation",
                    repair["before_sentence"],
                    repair.get("after_sentence", "pending"),
                ),
            ],
        )
        if key == "methane":
            text += "<p>The ordinary source is returned to composition when detach rewinds it to extracted. No existing ordinary-methane prefill name was found; methane_source_rate names a rate, a different quantity. The digest of the December rename's exact two-source migration matches the graph receipt. The earlier July refinement and August mirror repair show that the wrong binding predates that rename; the initial writer is not attributable from retained history.</p>\n"
        elif key == "vibrational":
            text += "<p>The measured domain seat chooses waves at 0.87, above the 0.63 bar. The accepted documentation review at 2026-12-16T19:32:14.449606Z routed the atomic-ion claim to accept with no failed check and physics accuracy 13.53/20. Its source evidence includes enriched text saying molecular or atomic state; the review admitted that wording instead of excluding atomic vibration.</p>\n"
        else:
            text += "<p>The domain seat chooses transport at 0.89. The stored fast-particle decision dates from November and offered no transport candidate, although the current binding includes two transport sources. total_torque remains fast_particles and the cumulative flux-surface sibling is transport; the siblings disagree. Only the authorized toroidal scalar is reclassified.</p>\n"
    mixed = record["mixed_species"]
    text += (
        "<h3>Mixed-species binding</h3>\n<p>" + html.escape(mixed["rule"]) + "</p>\n"
    )
    text += f"<p>Before repair: {mixed['count_before']}; after the recorded checkpoint: {mixed['count_after']}. The committed two-source methane control is detected; the four-path ion vibrational level is clean. Same-species helium-4 sources at prefill and accumulated locations are also clean.</p>\n"
    text += table(
        ["name", "DD sources", "checkpoint"],
        [(row["id"], "\n".join(row["sources"]), "before") for row in mixed["before"]]
        + [(row["id"], "\n".join(row["sources"]), "after") for row in mixed["after"]],
    )
    d = record["domain_reading"]
    text += f"<h3>Present domain seat on the pilot cohort</h3>\n<p>{len(d['names'])} names read; {len(d['disagreements'])} decided disagreements and {len(d['undecided'])} abstentions. Spend USD {d['cost_usd']:.8f} against USD 2. Stored values are the baseline read before this worker's corrections. A below-bar choice is reported separately and never used as a decision.</p>\n"
    text += table(
        ["name", "stored", "seat", "probability"],
        [
            (n["name"], n["stored"], n["choice"], n["probability"])
            for n in d["disagreements"]
        ],
    )
    text += "<h4>Abstentions</h4>\n" + table(
        ["name", "stored", "raw choice", "probability"],
        [
            (n["name"], n["stored"], n["choice"], n["probability"])
            for n in d["undecided"]
        ],
    )
    for key, title in [
        ("single_reader_flags", "Eight names flagged by one reader"),
        ("flagged_sound_plants", "Four sound plants flagged by readers"),
    ]:
        text += f"<h3>{title}</h3>\n<p>Reader words are reproduced verbatim; these rows carry no adjudication.</p>\n"
        text += table(
            ["name", "reader", "class", "reader reason"],
            [
                (n["name"], n["reader"], n["class"], n["reason"])
                for n in record["reader_flags"][key]
            ],
        )
    text += "<p>The JSON beside this page contains full before and after text, source bindings, receipt identities, query provenance and all 86 domain answers. Raw graph and model receipts stay in the worker run directory named there.</p>\n"
    return text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--reading-dir", type=Path, required=True)
    parser.add_argument("--snapshot", action="append", default=[])
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    before = load(args.run_dir / "before-graph.json")
    observations = [
        load(args.run_dir / (name + "-graph.json")) for name in args.snapshot
    ]
    old = {n["id"]: n for n in before["names"]}
    current = {n["id"]: n for observation in observations for n in observation["names"]}
    population = before["accepted"]
    labels = species_labels(population)
    baseline = [found for row in population if (found := mixed_species(row, labels))]
    latest_population = observations[-1].get("accepted") if observations else None
    if latest_population is None:
        latest_population = [
            dict(
                row,
                sources=[s["path"] for s in current[row["id"]]["sources"] if s["path"]],
            )
            if row["id"] in current
            else row
            for row in population
        ]
    after = [
        found for row in latest_population if (found := mixed_species(row, labels))
    ]
    cohort = load(HERE / "pilot-repeated-cohort.json")
    cohort_rows = cohort["sources"]
    control_paths = [
        row["path"]
        for row in cohort_rows
        if row.get("bound_name") == TARGETS["methane"]
    ]
    control = mixed_species(
        {"id": TARGETS["methane"], "sources": control_paths}, labels
    )
    clean = mixed_species(
        {
            "id": TARGETS["vibrational"],
            "sources": [s["path"] for s in old[TARGETS["vibrational"]]["sources"]],
        },
        labels,
    )
    helium = next(
        row
        for row in population
        if row["id"]
        == "accumulated_helium_4_prefill_equivalent_electron_count_due_to_gas_injection"
    )
    assert control and clean is None and mixed_species(helium, labels) is None
    repairs = {}
    phrases = {
        "methane": "It covers ordinary methane and carbon-13-labeled methane",
        "vibrational": "The label applies to molecular, partially molecular, or atomic ion species states",
        "torque": "This scalar is the toroidal component of",
    }
    for key, name in TARGETS.items():
        n = old[name]
        new = current.get(name)
        changed_sentences = [
            paragraph
            for paragraph in (new or {}).get("documentation", "").split("\n\n")
            if (
                "carbon-13" in paragraph.lower()
                if key == "methane"
                else "atomic" in paragraph.lower()
                if key == "vibrational"
                else "toroidal component" in paragraph
            )
        ]
        repairs[key] = {
            "before": n,
            "after": new,
            "before_sentence": next(
                p for p in n["documentation"].split("\n\n") if phrases[key] in p
            ),
            "after_sentence": "\n\n".join(changed_sentences),
            "accepted_docs_review_trace": review_trace(before, name),
        }
    edit_runs = {
        row["run_id"]
        for observation in observations
        for row in observation["names"]
        if row["id"] in TARGETS.values()
        and (row.get("run_id") or "").startswith("sn-edit-20261216T22")
    }
    changes = {
        entry["change"]["id"]: entry["change"]
        for observation in observations
        for entry in observation["changes"]
        if entry["change"].get("run_id") in edit_runs
    }
    receipts = [
        row for row in changes.values() if row.get("operation") == "provider_receipt"
    ]
    docs_cost = sum(float(row["from_name"]) for row in receipts)
    domain_reading = load(args.run_dir / "domain-reading.json")
    domain_names = [
        {
            key: value
            for key, value in row.items()
            if key not in {"sources", "raw_answer"}
        }
        for row in domain_reading["names"]
    ]
    domain_reading = {
        **{
            key: value
            for key, value in domain_reading.items()
            if key not in {"names", "disagreements", "undecided", "releases"}
        },
        "names": domain_names,
        "disagreements": [row for row in domain_names if row["differs"]],
        "undecided": [row for row in domain_names if not row["decided"]],
        "raw_answer_receipt": str(args.run_dir / "domain-reading.json"),
    }
    assert docs_cost + domain_reading["cost_usd"] <= 6
    vibrational_rows = (
        observations[0].get("accepted_vibrational", []) if observations else []
    )
    atomic_claims = [
        row
        for row in vibrational_rows
        if phrases["vibrational"] in (row.get("documentation") or "")
    ]
    record = {
        "base_revision": "9211b50c1658c2546c618f7dfd96d104389fe947",
        "checkpoints": args.snapshot,
        "raw_receipts": str(args.run_dir),
        "observed_before": before["observed_at"],
        "observed_after": observations[-1]["observed_at"] if observations else None,
        "read_query_receipts": before["query_receipts"],
        "accepted_property_control": before["property_control"],
        "repairs": repairs,
        "methane_binding_trace": methane_trace(before),
        "ordinary_methane_source": observations[-1]["source_properties"]
        if observations
        else None,
        "torque_domain_trace": {
            "admitted_stage": "name-domain decision stored during composition; retained across later source attachment",
            "recorded_choice": old[TARGETS["torque"]]["domain_decision_choice"],
            "recorded_at": old[TARGETS["torque"]]["domain_decision_at"],
            "recorded_candidates": old[TARGETS["torque"]]["domain_decision_candidates"],
            "inference": "Transport is absent from the stored candidate set, despite two current transport DD sources. The stored source-specific decision was not refreshed for the current general-source binding; this inference is based on the stored decision and current bindings, rather than a retained attach event.",
            "siblings": [
                old[name]
                for name in [
                    "total_torque",
                    "toroidal_cumulative_inside_flux_surface_torque",
                ]
            ],
            "current_source_records": observations[-1].get("torque_sources", [])
            if observations
            else [],
        },
        "atomic_vibration_recurrence": {
            "rule": "Among accepted names with vibrational in the identity, find the affirmative molecular, partially molecular, or atomic ion applicability sentence; this is a targeted exact-claim census, not a general natural-language physics audit.",
            "accepted_vibrational_names": len(vibrational_rows),
            "names_with_claim": [row["id"] for row in atomic_claims],
            "count": len(atomic_claims),
            "rows": vibrational_rows,
        },
        "spend": {
            "ceiling_usd": 6,
            "docs_cost_usd": docs_cost,
            "domain_cost_usd": domain_reading["cost_usd"],
            "total_usd": docs_cost + domain_reading["cost_usd"],
            "edit_runs": sorted(edit_runs),
            "provider_receipt_count": len(receipts),
            "provider_receipts": receipts,
            "stops": [
                row for row in changes.values() if row.get("origin") == "inline_review"
            ],
        },
        "mixed_species": {
            "rule": "Over every name at name_stage=accepted, compare its DD paths after replacing one explicit chemical/isotope segment by a wildcard. Flag two different species in the same remaining path shape when the spelling names at most one recognized species. Chemical segments are derived from summary species containers (gas injection prefill, accumulated, rates, fuelling/fueling and composition), excluding top, bottom, midplane and total; matches are then checked anywhere in every bound DD path. Longest spelling wins, and DD suffix deuterated maps to name prefix deuterated. Identical species at different locations stay clean. This is a conservative explicit-segment detector, not an audit of unlabelled array-index species or simultaneous temporal/locus mismatches.",
            "labels": labels,
            "accepted_before": len(population),
            "accepted_after": len(latest_population),
            "count_before": len(baseline),
            "before": baseline,
            "count_after": len(after),
            "after": after,
            "controls": {
                "methane_committed_cohort_paths": control_paths,
                "methane_detected": bool(control),
                "vibrational_clean": clean is None,
                "helium_locations_clean": mixed_species(helium, labels) is None,
            },
        },
        "domain_reading": domain_reading,
        "reader_flags": reader_rows(args.reading_dir),
        "repair_intent": load(args.run_dir / "repair-intent.json"),
        "commands": load(args.run_dir / "repair-commands.json"),
    }
    incomplete = [
        name
        for name in TARGETS.values()
        if not current.get(name) or current[name]["docs_stage"] != "accepted"
    ]
    record["completion"] = {
        "status": "blocked" if incomplete else "complete",
        "documentation_not_accepted": incomplete,
        "reason": "Methane binding and text are carbon-13 only; the two documentation-review attempts exhausted. Vibrational documentation and both domain corrections are accepted. The retry limit ends further repair attempts; documentation acceptance for methane remains required."
        if incomplete
        else "All three names and their documentation are accepted after repair.",
    }
    if args.verify:
        assert observations[-1].get("accepted")
        methane = current[TARGETS["methane"]]
        ion = current[TARGETS["vibrational"]]
        torque = current[TARGETS["torque"]]
        assert [s["path"] for s in methane["sources"]] == [
            "summary/gas_injection_prefill/methane_carbon_13/value"
        ]
        assert "carbon-13" in methane["documentation"].lower()
        assert "ordinary or carbon-13" not in methane["description"].lower()
        assert (
            "atomic" in ion["documentation"].lower()
            and "not applicable" in ion["documentation"].lower()
        )
        assert (
            ion["physics_domain"] == "waves" and torque["physics_domain"] == "transport"
        )
        assert all(
            current[name]["name_stage"] == "accepted" for name in TARGETS.values()
        )
        assert not incomplete, f"documentation_not_accepted: {incomplete}"
        ordinary = next(
            s["source"]
            for s in observations[-1]["source_properties"]
            if s["source"]["id"] == "dd:summary/gas_injection_prefill/methane/value"
        )
        assert ordinary["status"] == "extracted" and not ordinary.get("produced_sn_id")
        record["verified"] = True
    out = HERE / "flagged-names-repaired.json"
    serialized = json.dumps(record, indent=1) + "\n"
    assert len(serialized.encode()) <= 300000
    out.write_text(serialized)
    out.with_suffix(".html").write_text(page(record))
    print(
        json.dumps(
            {
                "checkpoints": args.snapshot,
                "mixed_species_before": len(baseline),
                "mixed_species_after": len(after),
                "controls_passed": 3,
                "domain_disagreements": len(record["domain_reading"]["disagreements"]),
                "domain_abstentions": len(record["domain_reading"]["undecided"]),
                "single_reader_names": 8,
                "sound_plants": 4,
                "verified": record.get("verified", False),
            }
        )
    )


if __name__ == "__main__":
    main()
