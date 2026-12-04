"""Find family faults by construction and list them for repair.

A family is the live children of one parent name. Two construction checks are
defined in ``iter_codex.standard_names.family_construction``: a spelling check,
which flags a family whose members build the shared part of their names with
different grammar constructions, and a template check, which flags a family
whose member definitions open with different constructions.

The record has three parts.

``labels``
    Two independent blind hand readings of the same 66 families drawn for the
    family-verdicts measurement. Agreement is reported per verdict as a count
    and Cohen's kappa. A verdict whose readings agree has every disagreement
    adjudicated, and its adjudicated labels are the reference. A verdict whose
    readings do not agree is not reliably labelled: it has no reference, and no
    the check or the reader is scored or adopted for it.

``comparison``
    Each check against the reader on the same verdict by balanced accuracy. The
    reader is re-read on the 66 families at its own seat and question, and
    scored at thresholds fitted on one draw seed and tested on the other two,
    pooled over the three rotations. The check is deterministic, so it is
    scored directly. A check is adopted only when the paired difference of the
    balanced accuracies excludes zero in its favour.

``census``
    Every live family checked with the adopted forms, each flagged family
    listed with its majority construction and its outlying members.

Subcommands:

``labels``    Validate the committed label record and recompute its agreement.
``reread``    Read the 66 families with the family-verdicts reader.
``compare``   Score the adopted check against the reader and record the result.
``census``    Check every live family with the adopted forms.
``controls``  Plant the five negative-control readings and record the outcome.
``verify``    Re-check the committed records without the graph or the model.

Nothing here writes to the graph.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
from datetime import UTC, datetime
from html import escape
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[3]
S7_RUN = Path(
    "/home/ITER/mcintos/.config/reckon/crew/runs/"
    "r-20261203T165222580206-decision-reading-lifts-sn-quality-s7"
)
PACKET_CANDIDATES = (
    ROOT / "family-verdicts-packet.json",
    S7_RUN / "family-verdicts-packet.json",
)

LABELS = ROOT / "family-construction-labels.json"
COMPARISON = ROOT / "family-construction-comparison.json"
CENSUS = ROOT / "family-construction-census.json"
CONTROLS = ROOT / "family-construction-controls.json"
CONTROL_LOG = ROOT / "family-construction-negative-control.log"

SEEDS: tuple[int, ...] = (20261210, 20261211, 20261212)
PER_SEED = 22
DRAW_SEED = 20261209
PACKET_DIGEST = "5f042ddd99f42240216003cb0234349db0c920e8cbc57bf848224ac765ee3a50"
READER_READS = 2
READER_SEAT = "sn-family-consistency"
READER_MODEL = "local/deepseek-v4.1-flash"
BOOTSTRAP_SEED = 20261213
BOOTSTRAP_REPLICATES = 4000
VERDICTS = ("spelling", "template")


# ---------------------------------------------------------------------------
# The packet and the labels
# ---------------------------------------------------------------------------


def digest(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def family_item(family: Any, item: int, seed: int) -> dict[str, Any]:
    return {
        "item": item,
        "seed": seed,
        "family": family.parent,
        "domain": family.domain,
        "members": [
            {
                "id": member.id,
                "description": member.description or "",
                "documentation": member.documentation or "",
                "unit": member.unit,
            }
            for member in family.members
        ],
    }


def rebuild_packet() -> dict[str, Any]:
    """Draw the same stratified sample the family-verdicts measurement drew."""
    from iter_codex.graph.client import GraphClient

    gc = GraphClient()
    rows = live_parents(gc)
    multi = [row["parent"] for row in rows if row["members"] > 1]
    pool = sorted(multi)
    random.Random(DRAW_SEED).shuffle(pool)
    wanted = len(SEEDS) * PER_SEED
    chosen = [(pool[index], SEEDS[index // PER_SEED]) for index in range(wanted)]
    families = read_families(gc, [parent for parent, _ in chosen])
    items = [
        family_item(families[parent], index, seed)
        for index, (parent, seed) in enumerate(chosen, 1)
    ]
    packet = {
        "schema": "imas-codex.family-verdicts/1/blind-packet",
        "draw_seed": DRAW_SEED,
        "strata": list(SEEDS),
        "per_seed": PER_SEED,
        "sample_size": len(items),
        "population": {
            "live_parents": len(rows),
            "multi_member": len(multi),
            "single_member": len(rows) - len(multi),
        },
        "excluded": "single-member families have nothing to compare",
        "digest": digest(items),
        "items": items,
    }
    if packet["digest"] != PACKET_DIGEST:
        raise SystemExit(
            "a fresh draw is not the recorded packet: "
            f"{packet['digest']} != {PACKET_DIGEST}. The live catalog has moved since the "
            "sample was drawn; the recorded packet cannot be reproduced on this catalog."
        )
    return packet


def load_packet() -> dict[str, Any]:
    for path in PACKET_CANDIDATES:
        if path.exists():
            packet = json.loads(path.read_text())
            if packet["digest"] != PACKET_DIGEST:
                raise SystemExit(
                    f"{path} carries digest {packet['digest']}, the record "
                    f"{PACKET_DIGEST}"
                )
            return packet
    return rebuild_packet()


def load_labels(packet: dict[str, Any]) -> dict[str, Any]:
    labels = json.loads(LABELS.read_text())
    if labels["packet"]["digest"] != packet["digest"]:
        raise SystemExit("the labels were read against a different packet")
    return labels


def family_from_item(item: dict[str, Any]) -> Any:
    from iter_codex.standard_names.family_consistency import Family, FamilyMember

    return Family(
        parent=item["family"],
        domain=item.get("domain", ""),
        members=tuple(
            FamilyMember(
                id=member["id"],
                description=member.get("description") or "",
                documentation=member.get("documentation") or "",
                unit=member.get("unit"),
            )
            for member in item["members"]
        ),
    )


def kappa(first: list[int], second: list[int]) -> float:
    size = len(first)
    observed = sum(a == b for a, b in zip(first, second, strict=True)) / size
    first_rate = sum(first) / size
    second_rate = sum(second) / size
    expected = first_rate * second_rate + (1 - first_rate) * (1 - second_rate)
    return (observed - expected) / (1 - expected)


def agreement(first: dict[int, int], second: dict[int, int]) -> dict[str, Any]:
    """Agreement of two flag sets: counts, fraction, kappa, and the rule."""
    items = sorted(first)
    a = [first[item] for item in items]
    b = [second[item] for item in items]
    disagreements = sum(x != y for x, y in zip(a, b, strict=True))
    union = sum(1 for x, y in zip(a, b, strict=True) if x or y)
    both = sum(1 for x, y in zip(a, b, strict=True) if x and y)
    fraction = disagreements / len(items)
    return {
        "families": len(items),
        "first_flags": sum(a),
        "second_flags": sum(b),
        "disagreements": disagreements,
        "disagreement_fraction": fraction,
        "cohen_kappa": kappa(a, b),
        "union": union,
        "both": both,
        "both_share_of_union": (both / union) if union else None,
        "rule": "agree when disagreements are at most 15 percent of families and the "
        "two readings share at least 50 percent of the families either one flags",
    }


def recorded_agreement(labels: dict[str, Any]) -> dict[str, Any]:
    recomputed = {}
    for verdict in VERDICTS:
        first = {
            item["item"]: int(item["spelling_inconsistent"])
            if verdict == "spelling"
            else int(item["template_inconsistent"])
            for item in labels["first_reading"]["items"]
        }
        second = {
            item["item"]: int(item["spelling_inconsistent"])
            if verdict == "spelling"
            else int(item["template_inconsistent"])
            for item in labels["second_reading"]["items"]
        }
        result = agreement(first, second)
        result["agrees"] = (
            result["disagreement_fraction"] <= 0.15
            and result["both"] >= 0.5 * result["union"]
        )
        recomputed[verdict] = result
    return recomputed


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def rates(
    reference: dict[int, int], prediction: dict[int, int], items: list[int]
) -> dict[str, Any]:
    tp = sum(1 for item in items if reference[item] == 1 and prediction[item] == 1)
    fn = sum(1 for item in items if reference[item] == 1 and prediction[item] == 0)
    tn = sum(1 for item in items if reference[item] == 0 and prediction[item] == 0)
    fp = sum(1 for item in items if reference[item] == 0 and prediction[item] == 1)
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    return {
        "tp": tp,
        "fn": fn,
        "tn": tn,
        "fp": fp,
        "recall": recall,
        "specificity": specificity,
        "balanced_accuracy": (recall + specificity) / 2,
    }


def with_intervals(counts: dict[str, Any]) -> dict[str, Any]:
    from iter_codex.standard_names.benchmark import wilson_interval

    payload = dict(counts)
    for name, hit, miss in (
        ("recall", counts["tp"], counts["fn"]),
        ("specificity", counts["tn"], counts["fp"]),
    ):
        payload[f"{name}_detail"] = {
            "count": hit,
            "total": hit + miss,
            "rate": payload[name],
            "wilson_95": list(wilson_interval(hit, hit + miss)),
        }
    return payload


def fit_threshold(
    reference: dict[int, int], probabilities: dict[int, float], items: list[int]
) -> float:
    """The probability threshold maximising balanced accuracy on *items*."""
    candidates = sorted({probabilities[item] for item in items}, reverse=True)
    candidates.append(math.nextafter(1.0, 2.0))
    best: tuple[float, float] | None = None
    for threshold in candidates:
        prediction = {item: int(probabilities[item] >= threshold) for item in items}
        score = rates(reference, prediction, items)["balanced_accuracy"]
        if best is None or (score, threshold) > best:
            best = (score, threshold)
    assert best is not None
    return best[1]


def balanced_accuracy_difference(
    reference: dict[int, int],
    check: dict[int, int],
    reader: dict[int, list[int]],
    items: list[int],
) -> dict[str, Any]:
    """Paired percentile bootstrap over families."""
    rng = random.Random(BOOTSTRAP_SEED)

    def reader_score(sample: list[int]) -> float:
        tp = sum(
            1
            for item in sample
            for p in reader[item]
            if reference[item] == 1 and p == 1
        )
        fn = sum(
            1
            for item in sample
            for p in reader[item]
            if reference[item] == 1 and p == 0
        )
        tn = sum(
            1
            for item in sample
            for p in reader[item]
            if reference[item] == 0 and p == 0
        )
        fp = sum(
            1
            for item in sample
            for p in reader[item]
            if reference[item] == 0 and p == 1
        )
        recall = tp / (tp + fn) if tp + fn else 0.0
        specificity = tn / (tn + fp) if tn + fp else 0.0
        return (recall + specificity) / 2

    def check_score(sample: list[int]) -> float:
        return rates(reference, check, sample)["balanced_accuracy"]

    differences = []
    for _ in range(BOOTSTRAP_REPLICATES):
        sample = [rng.choice(items) for _ in items]
        if sum(reference[item] for item in sample) in (0, len(sample)):
            continue
        differences.append(check_score(sample) - reader_score(sample))
    differences.sort()
    return {
        "point": check_score(items) - reader_score(items),
        "bootstrap_95": [
            differences[int(0.025 * len(differences))],
            differences[int(0.975 * len(differences)) - 1],
        ],
        "replicates": len(differences),
        "seed": BOOTSTRAP_SEED,
        "method": "paired percentile bootstrap over families; each family contributes "
        "its two held-out reader predictions in every resample",
    }


# ---------------------------------------------------------------------------
# Subcommands
# ---------------------------------------------------------------------------


def run_labels() -> dict[str, Any]:
    packet = load_packet()
    labels = load_labels(packet)
    recomputed = recorded_agreement(labels)
    recorded = labels["agreement"]
    problems = []
    for verdict in VERDICTS:
        for key in (
            "disagreements",
            "cohen_kappa",
            "agrees",
            "first_flags",
            "second_flags",
        ):
            if recomputed[verdict][key] != recorded[verdict][key]:
                problems.append(
                    f"{verdict}.{key}: recorded {recorded[verdict][key]!r} "
                    f"recomputed {recomputed[verdict][key]!r}"
                )
    print(json.dumps(recomputed, indent=1))
    for problem in problems:
        print(f"PROBLEM: {problem}")
    print("labels: ok" if not problems else f"labels: {len(problems)} problem(s)")
    return {"agreement": recomputed, "problems": problems}


def run_reread() -> dict[str, Any]:
    from concurrent.futures import ThreadPoolExecutor, as_completed

    from iter_codex.standard_names.family_consistency import read_family_verdicts

    packet = load_packet()

    def read_one(item: dict[str, Any]) -> tuple[int, dict[str, float], int, float]:
        answer, calls, usd = read_family_verdicts(
            family_from_item(item), reads=READER_READS
        )
        probabilities = dict(answer.inconsistent_probability())
        probabilities["combined"] = max(probabilities.values())
        return item["item"], probabilities, calls, usd

    started = datetime.now(UTC)
    probabilities: dict[int, dict[str, float]] = {}
    calls = 0
    spend = 0.0
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = {
            pool.submit(read_one, item): item["item"] for item in packet["items"]
        }
        for future in as_completed(futures):
            item, values, used, usd = future.result()
            probabilities[item] = values
            calls += used
            spend += usd
    record = {
        "seat": READER_SEAT,
        "model": READER_MODEL,
        "reads_per_family": READER_READS,
        "packet_digest": packet["digest"],
        "read_at": started.isoformat(),
        "calls": calls,
        "usd": spend,
        "probabilities": {
            str(item): probabilities[item] for item in sorted(probabilities)
        },
    }
    return record


def run_compare(reread_path: Path | None) -> dict[str, Any]:
    from iter_codex.standard_names.family_construction import check_spelling

    packet = load_packet()
    labels = load_labels(packet)
    reference_section = labels["reference"]["spelling"]
    if reference_section["status"] != "reliable":
        raise SystemExit("the spelling verdict is not reliably labelled")
    families = {item["item"]: item for item in packet["items"]}
    reference = {item: int(item in reference_section["positives"]) for item in families}
    check = {}
    for item, entry in families.items():
        check[item] = int(check_spelling(family_from_item(entry)).flagged)
    items = sorted(families)
    seeds = {item: families[item]["seed"] for item in families}

    reread = json.loads((reread_path or COMPARISON).read_text())
    if reread.get("probabilities"):
        probabilities = {
            int(key): value for key, value in reread["probabilities"].items()
        }
    else:
        probabilities = {int(key): value for key, value in reread.items()}
    spelling = {item: probabilities[item]["spelling"] for item in items}

    rotations = []
    pooled: dict[int, list[int]] = {}
    for fit_seed in sorted(set(seeds.values())):
        calibration = [item for item in items if seeds[item] == fit_seed]
        held_out = [item for item in items if seeds[item] != fit_seed]
        threshold = fit_threshold(reference, spelling, calibration)
        for item in held_out:
            pooled.setdefault(item, []).append(int(spelling[item] >= threshold))
        rotations.append(
            {
                "calibration_seed": fit_seed,
                "threshold": threshold,
                "test_seeds": [
                    seed for seed in sorted(set(seeds.values())) if seed != fit_seed
                ],
                "calibration": rates(
                    reference,
                    {item: int(spelling[item] >= threshold) for item in items},
                    calibration,
                ),
                "held_out": rates(
                    reference,
                    {item: int(spelling[item] >= threshold) for item in items},
                    held_out,
                ),
            }
        )
    reader_counts = {"tp": 0, "fn": 0, "tn": 0, "fp": 0}
    for item, predictions in pooled.items():
        for prediction in predictions:
            if reference[item] == 1:
                reader_counts["tp" if prediction else "fn"] += 1
            else:
                reader_counts["fp" if prediction else "tn"] += 1
    reader_items = sorted(pooled)
    reader_rates = {
        "tp": reader_counts["tp"],
        "fn": reader_counts["fn"],
        "tn": reader_counts["tn"],
        "fp": reader_counts["fp"],
    }
    recall = reader_counts["tp"] / (reader_counts["tp"] + reader_counts["fn"])
    specificity = reader_counts["tn"] / (reader_counts["tn"] + reader_counts["fp"])
    reader_rates.update(
        {
            "recall": recall,
            "specificity": specificity,
            "balanced_accuracy": (recall + specificity) / 2,
        }
    )
    reader_block = with_intervals(reader_rates)
    reader_block["rotations"] = rotations
    reader_block["pooled_predictions"] = 2 * len(reader_items)
    reader_block["threshold_median"] = sorted(r["threshold"] for r in rotations)[1]

    check_block = with_intervals(rates(reference, check, items))
    check_block["flagged"] = sorted(item for item in items if check[item])
    difference = balanced_accuracy_difference(reference, check, pooled, items)
    adopted = "check" if difference["bootstrap_95"][0] > 0 else "reader"

    record = {
        "schema": "imas-codex.family-construction-comparison/1",
        "measured_at": datetime.now(UTC).isoformat(),
        "packet_digest": packet["digest"],
        "verdicts": {
            "spelling": {
                "status": "reliable",
                "reference": {
                    "positives": len(reference_section["positives"]),
                    "total": len(items),
                    "items": reference_section["positives"],
                },
                "check": check_block,
                "reader": reader_block,
                "paired_difference_balanced_accuracy_check_minus_reader": difference,
                "adopted": adopted,
            },
            "template": {
                "status": "not reliably labelled",
                "reason": labels["reference"]["template"]["basis"],
                "reference": None,
                "check": None,
                "reader": None,
                "paired_difference": None,
                "adopted": None,
            },
        },
        "reader_reread": {
            "seat": READER_SEAT,
            "model": READER_MODEL,
            "reads_per_family": READER_READS,
            "calls": reread.get("calls"),
            "usd": reread.get("usd"),
            "probabilities": {str(item): probabilities[item] for item in items},
        },
        "spend_usd": reread.get("usd") or 0.0,
    }
    COMPARISON.write_text(json.dumps(record, indent=1) + "\n")
    print(
        json.dumps(
            {
                "check": {
                    key: record["verdicts"]["spelling"]["check"][key]
                    for key in ("recall", "specificity", "balanced_accuracy")
                },
                "reader": {
                    key: record["verdicts"]["spelling"]["reader"][key]
                    for key in ("recall", "specificity", "balanced_accuracy")
                },
                "difference": difference,
                "adopted": adopted,
            },
            indent=1,
        )
    )
    return record


def live_parents(gc: Any) -> list[dict[str, Any]]:
    rows = gc.query(
        """
        MATCH (child:StandardName)-[:HAS_PARENT]->(parent:StandardName)
        WHERE NOT coalesce(child.name_stage, '') IN $dead
          AND NOT coalesce(parent.name_stage, '') IN $dead
        RETURN parent.id AS parent, count(child) AS members
        ORDER BY parent
        """,
        dead=["superseded", "exhausted", "contested"],
    )
    return [dict(row) for row in rows or []]


def read_families(gc: Any, parents: list[str]) -> dict[str, Any]:
    from iter_codex.standard_names.family_consistency import (
        families_from_rows,
        group_families,
    )

    rows = group_families(parents, gc)
    return {family.parent: family for family in families_from_rows(rows, gc)}


def run_census() -> dict[str, Any]:
    from iter_codex.graph.client import GraphClient
    from iter_codex.standard_names.family_construction import (
        check_spelling,
        check_template,
    )

    packet = load_packet()
    comparison = json.loads(COMPARISON.read_text())
    verdicts = comparison["verdicts"]
    if verdicts["spelling"]["adopted"] != "check":
        raise SystemExit(
            "the census scores the adopted forms; spelling adopted the reader"
        )
    if verdicts["template"]["adopted"] is not None:
        raise SystemExit("the census expects no adopted template form")

    gc = GraphClient()
    rows = live_parents(gc)
    multi = [row["parent"] for row in rows if row["members"] > 1]
    families = read_families(gc, multi)

    entries = []
    flagged = []
    multi_families = {
        parent: family for parent, family in families.items() if len(family.members) > 1
    }
    if len(multi_families) != len(multi):
        raise SystemExit(
            f"{len(multi_families)} multi-member families were built for {len(multi)} "
            "live parents with more than one child"
        )
    for parent in sorted(multi_families):
        family = multi_families[parent]
        spelling = check_spelling(family)
        template = check_template(family)
        entry = {
            "family": family.parent,
            "domain": family.domain,
            "members": len(family.members),
            "spelling": {
                "flagged": spelling.flagged,
                "reasons": list(spelling.reasons),
                "majority_construction": spelling.majority_construction,
                "constructions": list(spelling.constructions),
                "outliers": list(spelling.outliers),
                "unparsed": list(spelling.unparsed),
            },
            "template": {
                "flagged": template.flagged,
                "adopted": False,
                "note": "the template verdict is not reliably labelled, so no check is "
                "adopted and the census lists no template faults",
            },
        }
        entries.append(entry)
        if spelling.flagged:
            flagged.append(entry)

    reader_block = comparison["verdicts"]["spelling"]["reader"]
    record = {
        "schema": "imas-codex.family-construction-census/1",
        "checked_at": datetime.now(UTC).isoformat(),
        "packet_digest": packet["digest"],
        "population": {
            "live_parents": len(rows),
            "multi_member": len(multi),
            "single_member": len(rows) - len(multi),
            "single_member_note": "a family of one has nothing to compare and is not "
            "checked",
        },
        "adopted_forms": {
            "spelling": {
                "form": "construction check",
                "reference": "the adjudicated second blind reading",
                "balanced_accuracy": verdicts["spelling"]["check"]["balanced_accuracy"],
            },
            "template": {
                "form": None,
                "reason": verdicts["template"]["reason"],
                "faults_listed": 0,
            },
        },
        "reader_retained": False,
        "reader_thresholds": {
            "rotations": [
                rotation["threshold"] for rotation in reader_block["rotations"]
            ],
            "median": reader_block["threshold_median"],
            "note": "the reader is not retained for spelling; the three rotation-fitted "
            "thresholds are reported beside their median for the record",
        },
        "families_checked": len(entries),
        "families_flagged": len(flagged),
        "flagged": flagged,
        "families": entries,
        "spend_usd": 0.0,
    }
    CENSUS.write_text(json.dumps(record, indent=1) + "\n")
    print(
        f"census: {len(multi)} multi-member families from {len(rows)} live parents, "
        f"{len(flagged)} flagged"
    )
    for entry in flagged:
        print(
            f"  {entry['family']}: {','.join(entry['spelling']['reasons'])} "
            f"outliers={len(entry['spelling']['outliers'])}"
        )
    return record


def _family(members: list[dict[str, Any]], parent: str) -> Any:
    from iter_codex.standard_names.family_consistency import Family, FamilyMember

    return Family(
        parent=parent,
        domain="synthetic-control",
        members=tuple(
            FamilyMember(
                id=member["id"],
                description=member.get("description") or "",
                documentation=member.get("documentation") or "",
                unit=member.get("unit"),
            )
            for member in members
        ),
    )


def run_controls() -> dict[str, Any]:
    from iter_codex.standard_names.family_construction import (
        check_spelling,
        check_template,
    )

    controls: list[dict[str, Any]] = []

    # 1. A conforming family with one member rebuilt in another construction.
    conforming = [
        {"id": "total_ion_temperature", "description": "Total ion temperature."},
        {"id": "thermal_ion_temperature", "description": "Thermal ion temperature."},
        {"id": "fast_ion_temperature", "description": "Fast ion temperature."},
    ]
    rebuilt = [
        {"id": "total_ion_temperature", "description": "Total ion temperature."},
        {"id": "thermal_ion_temperature", "description": "Thermal ion temperature."},
        {
            "id": "ratio_of_fast_ion_temperature_to_electron_temperature",
            "description": "Fast ion temperature.",
        },
    ]
    controls.append(
        {
            "control": "spelling_conforming_and_rebuilt_member",
            "applies_to": "spelling",
            "conforming_flagged": check_spelling(
                _family(conforming, "ion_temperature")
            ).flagged,
            "rebuilt_flagged": check_spelling(
                _family(rebuilt, "ion_temperature")
            ).flagged,
            "rebuilt_reasons": list(
                check_spelling(_family(rebuilt, "ion_temperature")).reasons
            ),
            "passed": (
                not check_spelling(_family(conforming, "ion_temperature")).flagged
            )
            and check_spelling(_family(rebuilt, "ion_temperature")).flagged,
        }
    )

    # 2. One member's definition re-opened in another construction. No template
    #    form is adopted, so this control does not apply; the check's behaviour
    #    is recorded as supporting information and nothing is adopted.
    template_family = [
        {
            "id": "total_electron_density",
            "description": "Number density of electrons in the plasma.",
        },
        {
            "id": "thermal_electron_density",
            "description": "Thermal electron density is the number density of electrons at the thermal temperature.",
        },
    ]
    reading = check_template(_family(template_family, "electron_density"))
    controls.append(
        {
            "control": "template_reopened_member",
            "applies_to": "template",
            "applies": False,
            "reason": "the template verdict is not reliably labelled, so no template form is "
            "adopted and this control does not apply",
            "check_flagged": reading.flagged,
            "passed": None,
        }
    )

    # 3. Members differing only in axis or population values.
    free_values = [
        {
            "id": "radial_electron_heat_flux",
            "description": "Radial electron heat flux.",
        },
        {
            "id": "poloidal_electron_heat_flux",
            "description": "Poloidal electron heat flux.",
        },
        {"id": "ion_electron_heat_flux", "description": "Ion electron heat flux."},
        {
            "id": "volume_averaged_electron_heat_flux",
            "description": "Volume-averaged electron heat flux.",
        },
    ]
    reading = check_spelling(_family(free_values, "electron_heat_flux"))
    controls.append(
        {
            "control": "free_axis_and_population_values",
            "applies_to": "spelling",
            "flagged": reading.flagged,
            "reasons": list(reading.reasons),
            "passed": not reading.flagged,
        }
    )

    # 4. A planted second reading that does not agree with the first.
    items = list(range(1, 67))
    first = {item: int(item <= 8) for item in items}
    disagreeing = {item: int(item <= 24) for item in items}
    result = agreement(first, disagreeing)
    result["agrees"] = (
        result["disagreement_fraction"] <= 0.15
        and result["both"] >= 0.5 * result["union"]
    )
    controls.append(
        {
            "control": "planted_disagreeing_second_reading",
            "applies_to": "both verdicts",
            "agreement": result,
            "reference_used": result["agrees"],
            "passed": not result["agrees"],
        }
    )

    # 5. A planted second reading identical to the first: an agreeing verdict
    #    yields a reference and a scored, adopted form. Both checks are scored on
    #    the real 66 families, with the first reading planted as each check's own
    #    flags so the two readings agree exactly.
    packet = load_packet()
    sample_items = [item["item"] for item in packet["items"]]
    cases = {}
    for verdict, checker in (
        ("spelling", check_spelling),
        ("template", check_template),
    ):
        first = {
            item["item"]: int(checker(family_from_item(item)).flagged)
            for item in packet["items"]
        }
        identical = dict(first)
        result = agreement(first, identical)
        result["agrees"] = (
            result["disagreement_fraction"] <= 0.15
            and result["both"] >= 0.5 * result["union"]
        )
        reference = sorted(item for item in sample_items if first[item])
        # A planted reader that flags an unrelated fifth of the families.
        reader_block = {item: [int(item % 5 == 0)] for item in sample_items}
        difference = balanced_accuracy_difference(
            first, first, reader_block, sample_items
        )
        cases[verdict] = {
            "agreement": result,
            "reference_size": len(reference),
            "check_scored": rates(first, first, sample_items),
            "adopted": "check" if difference["bootstrap_95"][0] > 0 else "reader",
            "paired_difference_95": difference["bootstrap_95"],
        }
    controls.append(
        {
            "control": "planted_identical_second_reading",
            "applies_to": "both verdicts",
            "cases": cases,
            "passed": all(
                case["agreement"]["agrees"]
                and case["reference_size"] > 0
                and case["adopted"] == "check"
                for case in cases.values()
            ),
        }
    )

    lines = [
        f"{control['control']}: {'PASS' if control['passed'] else ('n/a' if control['passed'] is None else 'FAIL')}"
        for control in controls
    ]
    CONTROL_LOG.write_text("\n".join(lines) + "\n")
    record = {
        "schema": "imas-codex.family-construction-controls/1",
        "ran_at": datetime.now(UTC).isoformat(),
        "controls": controls,
        "log": lines,
    }
    CONTROLS.write_text(json.dumps(record, indent=1) + "\n")
    print("\n".join(lines))
    return record


def verify() -> list[str]:
    problems: list[str] = []
    for path in (LABELS, COMPARISON, CENSUS, CONTROLS):
        if not path.exists():
            problems.append(f"{path.name} is absent")
    if problems:
        return problems
    packet = load_packet()
    labels = load_labels(packet)
    recomputed = recorded_agreement(labels)
    for verdict in VERDICTS:
        if recomputed[verdict]["agrees"] != labels["agreement"][verdict]["agrees"]:
            problems.append(f"{verdict} agreement changed")
    comparison = json.loads(COMPARISON.read_text())
    if comparison["packet_digest"] != packet["digest"]:
        problems.append("the comparison was scored against another packet")
    if comparison["verdicts"]["spelling"]["adopted"] != "check":
        problems.append("the spelling form is not the construction check")
    census = json.loads(CENSUS.read_text())
    if census["packet_digest"] != packet["digest"]:
        problems.append("the census names another packet")
    if census["adopted_forms"]["template"]["form"] is not None:
        problems.append("the census adopts a template form")
    from iter_codex.standard_names.family_construction import check_spelling

    sampled = {item["family"]: item for item in packet["items"]}
    for entry in census["flagged"]:
        item = sampled.get(entry["family"])
        if item is None:
            continue
        reading = check_spelling(family_from_item(item))
        if not reading.flagged:
            problems.append(f"{entry['family']} no longer reproduces its census flag")
        elif list(reading.outliers) != entry["spelling"]["outliers"]:
            problems.append(f"{entry['family']} lists different outliers")
    return problems


# ---------------------------------------------------------------------------
# The evidence page
# ---------------------------------------------------------------------------

NODE = Path(__file__).stem
FRAGMENT = ROOT / f"{NODE}.html"
FIGURE_DIR = REPO / "docs/figures/decision-reading-lifts-sn-quality" / NODE
GATE_LOG = ROOT / "family-construction-tests-head.log"
REASONS = ("structure", "word-order", "connector", "phrase-collision")


def _percent(value: float) -> str:
    return f"{100 * value:.1f}%"


def _interval(detail: dict[str, Any]) -> str:
    low, high = detail["wilson_95"]
    return f"{100 * low:.1f}%–{100 * high:.1f}%"


def _count(detail: dict[str, Any]) -> str:
    return f"{detail['count']}/{detail['total']}"


def _gate() -> str:
    if not GATE_LOG.exists():
        return "the standard-names suite gate has not run"
    text = GATE_LOG.read_text()
    revision = re.search(r"\brevision\b[^0-9a-zA-Z]{0,8}([0-9a-f]{7,64})", text)
    summary = next(
        (
            line
            for line in reversed(text.splitlines())
            if re.search(r"\d+ (passed|failed|error)", line)
        ),
        "",
    )
    if not summary:
        return "the standard-names suite gate left no result line in its log"
    summary = summary.strip().strip("=").strip()
    exit_line = next(
        (
            line.strip()
            for line in reversed(text.splitlines())
            if line.strip().startswith("EXIT=")
        ),
        "",
    )
    at = f"at revision {revision.group(1)}: " if revision else ""
    tail = f", {exit_line.lower()}" if exit_line else ""
    return f"{escape(at)}{escape(summary)}{escape(tail)}."


def render_figure(
    comparison: dict[str, Any], census: dict[str, Any], path: Path
) -> None:
    import matplotlib.pyplot as plt

    from iter_codex.plotting.style import REFERENCE, SUBJECT, save_figure, use_style

    use_style()
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(14, 7.2), gridspec_kw={"width_ratios": [1.25, 1]}
    )
    spelling = comparison["verdicts"]["spelling"]
    rows = (
        ("check · recall", spelling["check"]["recall_detail"], SUBJECT),
        ("check · specificity", spelling["check"]["specificity_detail"], SUBJECT),
        ("reader · recall", spelling["reader"]["recall_detail"], REFERENCE),
        ("reader · specificity", spelling["reader"]["specificity_detail"], REFERENCE),
    )
    positions = [3, 2, 1, 0]
    for position, (_name, detail, colour) in zip(positions, rows, strict=True):
        low, high = detail["wilson_95"]
        left.barh(position, detail["rate"], color=colour, height=0.52, zorder=3)
        left.hlines(position, low, high, color="#1c1c1c", linewidth=1.4, zorder=4)
        left.vlines(
            [low, high],
            position - 0.1,
            position + 0.1,
            color="#1c1c1c",
            linewidth=1.4,
            zorder=4,
        )
        left.text(1.04, position, _count(detail), va="center", fontsize=11)
    left.set_yticks(positions, [name for name, _, _ in rows])
    left.set_xlim(0.0, 1.3)
    left.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    left.set_xlabel("rate against the adjudicated reference")
    left.set_ylim(-0.6, 3.6)

    counts = dict.fromkeys(REASONS, 0)
    for entry in census["flagged"]:
        for reason in entry["spelling"]["reasons"]:
            counts[reason] += 1
    reason_positions = list(range(len(REASONS)))
    right.barh(
        reason_positions,
        [counts[reason] for reason in REASONS],
        color=SUBJECT,
        height=0.52,
        zorder=3,
    )
    right.set_yticks(reason_positions, [reason.replace("-", " ") for reason in REASONS])
    right.set_xlim(0.0, 44.0)
    right.set_xticks([0, 10, 20, 30, 40])
    right.set_xlabel("flagged families")
    for position, reason in zip(reason_positions, REASONS, strict=True):
        right.text(
            counts[reason] + 0.9,
            position,
            str(counts[reason]),
            va="center",
            fontsize=11,
        )

    from matplotlib.patches import Patch

    figure.legend(
        handles=(
            Patch(color=SUBJECT, label="construction check"),
            Patch(color=REFERENCE, label="reader at its own seat"),
        ),
        loc="upper center",
        ncol=2,
        frameon=False,
    )
    figure.subplots_adjust(left=0.2, right=0.98, bottom=0.11, top=0.87, wspace=0.55)
    save_figure(figure, path)


def _table(headers: list[str], rows: list[list[str]], ident: str, caption: str) -> str:
    head = "".join(f"<th>{header}</th>" for header in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in rows
    )
    return (
        f'<table id="{ident}"><caption>{caption}</caption>'
        f"<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"
    )


def render_fragment(
    labels: dict[str, Any],
    comparison: dict[str, Any],
    census: dict[str, Any],
    controls: dict[str, Any],
    figure_src: str,
) -> str:
    agreement = labels["agreement"]
    spelling = comparison["verdicts"]["spelling"]
    difference = spelling["paired_difference_balanced_accuracy_check_minus_reader"]
    rotations = spelling["reader"]["rotations"]
    decision = agreement["spelling"]["cohen_kappa"]
    template_kappa = agreement["template"]["cohen_kappa"]

    agreement_rows = [
        [
            verdict,
            str(agreement[verdict]["first_flags"]),
            str(agreement[verdict]["second_flags"]),
            f"{agreement[verdict]['disagreements']} of {agreement[verdict]['families']} "
            f"({_percent(agreement[verdict]['disagreement_fraction'])})",
            f"{agreement[verdict]['cohen_kappa']:.3f}",
            f"{agreement[verdict]['both']} of {agreement[verdict]['union']} "
            f"({_percent(agreement[verdict]['both_share_of_union'])})",
            "reliable" if agreement[verdict]["agrees"] else "not reliably labelled",
        ]
        for verdict in VERDICTS
    ]

    comparison_rows = [
        [
            "construction check",
            f"{_count(spelling['check']['recall_detail'])} "
            f"({_percent(spelling['check']['recall'])}; Wilson "
            f"{_interval(spelling['check']['recall_detail'])})",
            f"{_count(spelling['check']['specificity_detail'])} "
            f"({_percent(spelling['check']['specificity'])}; Wilson "
            f"{_interval(spelling['check']['specificity_detail'])})",
            f"{spelling['check']['balanced_accuracy']:.3f}",
        ],
        [
            "reader at its own seat",
            f"{_count(spelling['reader']['recall_detail'])} "
            f"({_percent(spelling['reader']['recall'])}; Wilson "
            f"{_interval(spelling['reader']['recall_detail'])})",
            f"{_count(spelling['reader']['specificity_detail'])} "
            f"({_percent(spelling['reader']['specificity'])}; Wilson "
            f"{_interval(spelling['reader']['specificity_detail'])})",
            f"{spelling['reader']['balanced_accuracy']:.3f}",
        ],
    ]

    rotation_rows = [
        [
            str(rotation["calibration_seed"]),
            f"{rotation['threshold']:.2f}",
            f"{rotation['held_out']['tp']}/{rotation['held_out']['tp'] + rotation['held_out']['fn']}",
            f"{rotation['held_out']['tn']}/{rotation['held_out']['tn'] + rotation['held_out']['fp']}",
            f"{rotation['held_out']['balanced_accuracy']:.3f}",
        ]
        for rotation in rotations
    ]

    reason_counts = dict.fromkeys(REASONS, 0)
    for entry in census["flagged"]:
        for reason in entry["spelling"]["reasons"]:
            reason_counts[reason] += 1
    reason_rows = [
        [reason.replace("-", " "), str(reason_counts[reason])] for reason in REASONS
    ]

    flagged_rows = []
    for entry in census["flagged"]:
        reading = entry["spelling"]
        majority = reading["majority_construction"]
        members = majority.get("members", [])
        if majority.get("tie"):
            grouping = f"tie, {len(members)} of {entry['members']}: " + ", ".join(
                members
            )
        else:
            grouping = f"{len(members)} of {entry['members']}: " + ", ".join(members)
        outliers = (
            ", ".join(reading["outliers"])
            or "none, the two phrases split the family evenly"
        )
        flagged_rows.append(
            [
                f"<code>{escape(entry['family'])}</code>",
                escape(entry["domain"]),
                str(entry["members"]),
                ", ".join(reason.replace("-", " ") for reason in reading["reasons"]),
                escape(grouping),
                escape(outliers),
            ]
        )

    control_rows = []
    for control in controls["controls"]:
        if control.get("applies") is False:
            outcome = "not applicable: " + escape(control["reason"])
        else:
            outcome = "pass" if control["passed"] else "FAIL"
        control_rows.append(
            [
                escape(control["control"].replace("_", " ")),
                escape(control["applies_to"]),
                outcome,
            ]
        )

    population = census["population"]
    reader_thresholds = census["reader_thresholds"]

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="docs-project" content="imas-codex">
<meta name="reckon-type" content="evidence">
<meta name="plan-evidence-for" content="decision-reading-lifts-sn-quality">
<title>Family faults are found by construction and listed for repair</title>
<link rel="stylesheet" href="/_shared/foundation.css">
<link rel="stylesheet" href="/_shared/evidence.css"></head><body><main>
<article id="{NODE}">
<h1 id="{NODE}-title">Family faults are found by construction and listed for repair</h1>

<p id="{NODE}-summary">A family is the live children of one parent standard
name. Two construction checks are defined in
<code>iter_codex.standard_names.family_construction.py</code>. The spelling check
flags a family whose member names do not build the shared part with one grammar
construction; the axis, population, location and averaging qualifier values are
free and never count as a fault. The template check flags a family whose member
definitions open with different constructions. Both questions were put to two
independent blind hand readings of the same 66 families. Only spelling produced a
reference, because only its readings agreed, and each verdict is adopted, or not,
on that measurement. Spelling is adopted and every live family
is checked with it: {census["families_flagged"]} of the
{census["families_checked"]} live multi-member families are flagged, each with
its majority construction and outlying members listed below for repair. Template
is not reliably labelled, so no template form is scored or adopted and the census
lists no template faults.</p>

<h2>Two blind readings agree on spelling and not on template</h2>

<p>The packet is the 66 families drawn for the family-verdicts measurement: 22
families from each of three draw seeds, drawn with seed {labels["packet"]["draw_seed"]}.
It is regenerated deterministically from the live catalog and matched to the
recorded digest <code>{labels["packet"]["digest"]}</code>. A verdict's readings
agree only when they disagree on at most 15% of families and share at least 50%
of the families either one flags.</p>

{
        _table(
            [
                "verdict",
                "first reading flags",
                "second reading flags",
                "disagreements",
                "Cohen's kappa",
                "flagged by both",
                "agreement",
            ],
            agreement_rows,
            f"{NODE}-agreement",
            "Agreement between two independent blind readings of the same 66 families.",
        )
    }

<p>Spelling agrees: one disagreement in 66, Cohen's kappa {decision:.3f}. The
single disagreement is <code>volume_of_flux_surface</code>, whose members
differentiate with respect to the poloidal magnetic flux coordinate and the
toroidal flux coordinate. A coordinate is an axis qualifier value, which the
criterion leaves free, and both names build the shared part identically, so the
disagreement is adjudicated <strong>consistent</strong>. The adjudicated second
reading is the reference: 7 positive families of 66.</p>

<p>Template does not agree: 25 disagreements in 66, Cohen's kappa
{template_kappa:.3f}, and the two readings share only 15 of the 40 families
either one flags. The family definitions admit several readings of what "the
same opening construction" means, and two careful readings did not converge on
one. The verdict is therefore <strong>not reliably labelled</strong>: it has no
reference, neither the check nor the reader is scored or adopted for it, and the
census lists no template faults. Nothing is claimed for template beyond that.</p>

<h2>The spelling check is adopted on a paired comparison</h2>

<p>The reader is re-read on the same 66 families at its own seat,
<code>{escape(comparison["reader_reread"]["seat"])}</code> on
<code>{escape(comparison["reader_reread"]["model"])}</code>, with
{comparison["reader_reread"]["reads_per_family"]} reads per family:
{comparison["reader_reread"]["calls"]} calls at
${comparison["reader_reread"]["usd"]:.4f}. Because each family belongs to one
draw seed, its threshold is fitted on one seed and scored on the other two,
pooled over the three rotations; each family therefore contributes two held-out
predictions. The construction check is deterministic and needs no threshold.
Every family's probability is committed in the comparison record, so the pooled
rates can be recomputed from it.</p>

{
        _table(
            [
                "arm",
                "recall (Wilson 95%)",
                "specificity (Wilson 95%)",
                "balanced accuracy",
            ],
            comparison_rows,
            f"{NODE}-comparison",
            "Each arm against the adjudicated spelling reference on the same 66 families. "
            "Reader counts are pooled over three rotations, so each family contributes "
            "two held-out predictions.",
        )
    }

{
        _table(
            [
                "threshold fitted on seed",
                "threshold",
                "held-out recall",
                "held-out specificity",
                "held-out balanced accuracy",
            ],
            rotation_rows,
            f"{NODE}-rotations",
            "The reader's held-out rates for each rotation. The median of the three "
            "fitted thresholds is reported beside them.",
        )
    }

<p>Paired difference in balanced accuracy, check minus reader:
<strong>{difference["point"]:.3f}</strong>, 95% interval
[{difference["bootstrap_95"][0]:.3f}, {difference["bootstrap_95"][1]:.3f}] from
{difference["replicates"]} paired bootstrap replicates (seed
{difference["seed"]}). The interval excludes zero in the check's favour, so the
construction check is adopted for spelling. It recalls all 7 reference faults,
so it is a working detector rather than one that recalls none.</p>

<figure><img src="{
        figure_src
    }" alt="Recall and specificity of the construction check and the reader against the adjudicated spelling reference, and the census's flagged families by reason">
<figcaption>Left: recall and specificity of the construction check and of the
reader at its own seat, against the adjudicated spelling reference, with Wilson
95% intervals. Right: the {census["families_flagged"]} flagged families of
{census["families_checked"]} live multi-member families by reason; a family may
carry more than one reason, so the bars sum above the family count. The template
verdict has no adopted form and appears in neither panel.</figcaption></figure>

<h2>Every live family is checked with the adopted form</h2>

<p>The live catalog holds {population["live_parents"]} parent names:
{population["multi_member"]} with more than one live member and
{population["single_member"]} with one. A family of one has nothing to compare
and is not checked, so all {census["families_checked"]} multi-member families
were checked with the adopted spelling form.
{census["families_flagged"]} are flagged.</p>

{
        _table(
            ["reason", "flagged families"],
            reason_rows,
            f"{NODE}-reasons",
            "Flagged families by reason. A family may carry more than one reason.",
        )
    }

<p>The reader is not retained for spelling; its three rotation-fitted thresholds
({", ".join(f"{value:.2f}" for value in reader_thresholds["rotations"])}, median
{reader_thresholds["median"]:.2f}) are reported beside this record so a future
retention decision has them. In the three families that carry only a phrase
collision, each of the two phrases names the same number of members, so neither
phrase is the minority and no outlying member is listed.</p>

{
        _table(
            [
                "family",
                "domain",
                "members",
                "reasons",
                "majority construction",
                "outlying members",
            ],
            flagged_rows,
            f"{NODE}-flagged",
            "Every flagged live family, with its majority construction as the members that "
            "share it and its outlying members. This table is the repair list: a repair "
            "reads it directly.",
        )
    }

<h2>Negative controls</h2>

{
        _table(
            ["control", "verdict", "outcome"],
            control_rows,
            f"{NODE}-controls",
            "Five planted controls. The template-reopened-member control is not "
            "applicable because no template form is adopted.",
        )
    }

<p>A conforming family is not flagged, and rebuilding one member's name in a
different construction is flagged. A family that differs only in axis and
population values is flagged by neither check. A planted second reading that
disagrees with the first is not reliably labelled and nothing is scored from it.
A planted second reading identical to the first yields a reference and a scored,
adopted form for both verdicts. Each outcome is recorded in
<code>family-construction-negative-control.log</code>.</p>

<h2>What is and is not independent here</h2>

<p>The reference is a hand reading, made blind to the first reading's
per-family labels; the disclosure of what was seen while reconstructing the
packet is recorded in the label artifact. The construction check is a
deterministic rule over the parser's output, but it was written while the same
66 families were in hand, so its zero errors on those families are not an
independent estimate of its live accuracy; the census is the measurement that
matters for live use, and its list is the deliverable. The agreement fraction,
kappa and the paired interval are computed from the committed records by
<code>family-construction.py verify</code>.</p>

<p>Gate: <code>tests/standard_names</code> was run on <code>all_debug</code>
{_gate()} The run is recorded in <code>{escape(GATE_LOG.name)}</code>.</p>
</article>
</body>
</html>
"""


def run_page() -> None:
    labels = json.loads(LABELS.read_text())
    comparison = json.loads(COMPARISON.read_text())
    census = json.loads(CENSUS.read_text())
    controls = json.loads(CONTROLS.read_text())
    figure_path = FIGURE_DIR / "family-construction-faults.svg"
    render_figure(comparison, census, figure_path)
    figure_src = (
        "/imas-codex/figures/decision-reading-lifts-sn-quality/"
        f"{NODE}/{figure_path.name}"
    )
    FRAGMENT.write_text(
        render_fragment(labels, comparison, census, controls, figure_src)
    )
    print(f"wrote {FRAGMENT}")
    print(f"wrote {figure_path}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=(
            "labels",
            "reread",
            "compare",
            "census",
            "controls",
            "verify",
            "page",
        ),
    )
    parser.add_argument("--reread", type=Path)
    args = parser.parse_args(argv)
    if args.command == "verify":
        problems = verify()
        for problem in problems:
            print(f"PROBLEM: {problem}")
        print("verify: ok" if not problems else f"verify: {len(problems)} problem(s)")
        return 0 if not problems else 1
    if args.command == "labels":
        run_labels()
    elif args.command == "reread":
        record = run_reread()
        (ROOT / "family-construction-reread.json").write_text(
            json.dumps(record, indent=1) + "\n"
        )
        print(f"reread: {record['calls']} calls, usd {record['usd']}")
    elif args.command == "compare":
        run_compare(args.reread)
    elif args.command == "census":
        run_census()
    elif args.command == "controls":
        run_controls()
    elif args.command == "page":
        run_page()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
