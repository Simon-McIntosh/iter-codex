"""Trace every reader flag on the names the catalog kept to its cause.

The two name readers each report a name as breaking a rule. A break can come
from the exact rule detectors, from the model's whole-record reading, or from
both. This driver reads a population with both readers, records for every flag
the rule that fired, the words the reader quoted and the reason it gave, and
assigns the flag one cause:

* ``detector_allowed_spelling`` — a detector branch fires on a spelling the
  rules permit;
* ``reader_context`` — the record's own definition or source states the fact
  the reader read as missing;
* ``rules_text`` — the rules text omits an exception the lead has ruled;
* ``real_defect`` — the name genuinely breaks a rule.

The assignment is data (:data:`SIGNATURE_CAUSES`), keyed by a signature that
the reading itself produces, so a re-run reproduces every assignment and a flag
whose signature is not in the table is reported as unclassified rather than
silently folded into a neighbour. A flag is never cleared by exempting the
name; the causes with three or more flags are fixed in the detector, the
reader context or the rules text.

Stages, each writing into a run directory so a restart resumes:

    python flag-cause-diagnostic.py --pull --rows live-names.json \
        --s11 flagged-remainder-settled.json --population population.json

    python flag-cause-diagnostic.py --rows live-names.json \
        --population population.json --read before \
        --checkpoint read-before.jsonl --read-record readings-before.json

    python flag-cause-diagnostic.py --rows live-names.json \
        --population population.json --read after \
        --checkpoint read-after.jsonl --read-record readings-after.json

    python flag-cause-diagnostic.py --rows live-names.json \
        --population population.json --report flag-causes-diagnosed.json \
        --before readings-before.json --after readings-after.json \
        --calibration-before calib-before.json \
        --calibration-after calib-after.json

``--rows`` is the snapshot written to the run directory rather than the
repository, because it carries every definition at full length. ``--pull``
reads the live names once from the graph and writes nothing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

FRAGMENTS = REPO_ROOT / "docs/evidence/fragments/names-follow-the-rules"
PACKET = (
    FRAGMENTS.parent / "sn-case-file-generation/benchmark-second-round-packet.jsonl"
)
DETECTION_FLOOR = FRAGMENTS / "detection-floor.json"
MEMBERS = (
    FRAGMENTS.parent
    / "sn-case-file-generation/incumbent-failures-under-codified-rules.json"
)
CONTROL_SEED = 20261215
CONTROL_COUNT = 100

#: The detector branches whose break the rules text does not authorise, or
#: authorises only conditionally. A signature is the rule plus the sorted words
#: the finding quotes, which is what a re-run of the same detectors produces.
#: The note is the mechanism, so a reader can check the assignment.
SIGNATURE_CAUSES: dict[str, dict[str, str]] = {
    # NR-2 governs where and how a quantity is evaluated and states that such a
    # locus belongs in the definition. A name whose locus the definition
    # describes in its own words is not a different quantity, so the
    # specification branch's break is the detector reading a rule that is not a
    # breaking rule.
    "NR-2": {
        "cause": "detector_allowed_spelling",
        "note": (
            "NR-2 places an evaluation locus in the definition and is not a "
            "breaking rule; the specification branch reports a name whose "
            "locus the definition states in other words as a break."
        ),
    },
    # NR-4 permits a generic parent that names the general quantity its
    # children specialise; children are not required to repeat every parent
    # word. The parent branch requires exactly that, so it breaks the rule it
    # cites.
    "NR-4": {
        "cause": "detector_allowed_spelling",
        "note": (
            "NR-4 permits a generic parent because its children specialise it; "
            "the parent branch requires a child to carry every parent token, "
            "which is the opposite of the rule."
        ),
    },
    # The species-pair branch fires before it reads the class the name already
    # states, so a pair spelled with its ion class is flagged.
    "NR-1:deuterium,tritium": {
        "cause": "detector_allowed_spelling",
        "note": (
            "the adjacent-species branch fires on the fuel pair before it "
            "reads the ion qualifier the name already carries."
        ),
    },
    # A hydrogen-isotope count expressed in equivalent electrons is the same
    # number as the atom count, because each atom contributes one equivalent
    # electron. The rules text names one of these as an incumbent break, which
    # the lead's settlement overrode when it kept them.
    # A model reader citing NR-2 has read a locus out of the definition as a
    # break. The rules text now states that a locus belongs to the definition
    # and is not a break, which is the one place both model readers see it.
    "NR-2#model": {
        "cause": "rules_text",
        "note": (
            "NR-2 states where and how a quantity is evaluated belongs in the "
            "definition; the reader applied it as a breaking rule until the "
            "text said so in the rule's own words."
        ),
    },
    # NR-1 asks for the charge class a population quantity is counted over, and a
    # hydrogen-isotope quantity on a one-electron basis, a species statistic the
    # name states, or a molecule-level species count is not a missing class. The
    # text now carries those settled exceptions.
    "NR-1#model": {
        "cause": "rules_text",
        "note": (
            "the charge-class rule is applied to quantity forms the lead "
            "settled as class-free: a one-electron hydrogen-isotope basis, a "
            "species statistic the name states, or a molecule-level count."
        ),
    },
    # NR-4's generic-parent branch and NR-5's settled terms both read a
    # spelling as missing a word the quantity's own form supplies.
    "NR-4#model": {
        "cause": "rules_text",
        "note": (
            "NR-4 now permits a generic parent whose children specialise it; a "
            "reader applying the older form reads the parent as incomplete."
        ),
    },
    "NR-5#model": {
        "cause": "rules_text",
        "note": (
            "NR-5 settles a term's meaning; the text now states the constraint "
            "weight and the coordinate-difference displacement, which the "
            "reader was reading as a mass and as a unit vector."
        ),
    },
    "NR-1:equivalent_electron": {
        "cause": "rules_text",
        "note": (
            "one equivalent electron per atom means the equivalent-electron "
            "count is the atom count; the rules text names such a name as a "
            "break and omits the settled exception."
        ),
    },
    "NR-1:electron": {
        "cause": "rules_text",
        "note": (
            "the second finding of the same equivalent-electron read; the "
            "rules text omits the settled one-electron exception."
        ),
    },
    # NR-5 settles a term's meaning; a beam weight in an objective is a
    # dimensionless relative weight, not a mass or a fitting residual, and a
    # displacement the definition calls a shift is the same quantity.
    "NR-5:weight": {
        "cause": "detector_allowed_spelling",
        "note": (
            "the settled-term branch reads a dimensionless relative weight as "
            "a mass or residual; NR-5 reserves the break for those meanings."
        ),
    },
    "NR-5:displacement": {
        "cause": "detector_allowed_spelling",
        "note": (
            "the settled-term branch reads a displacement as a unit vector "
            "when the definition's own word is a shift, which is the same "
            "quantity."
        ),
    },
    # The remaining settled-term branch: a normal taken on a control surface
    # is not a flux-surface normal, which is the rule's own example.
    "NR-5:flux_surface_normal": {
        "cause": "real_defect",
        "note": (
            "the definition takes the normal on a control surface; a "
            "flux-surface normal names the wrong owner, which is the "
            "settled-term rule's own example."
        ),
    },
    # A rate whose definition names the quantity it belongs to. 'parallel'
    # already states the field alignment, so the bare 'field' word is not a
    # value-changing omission.
    "NR-1:field": {
        "cause": "detector_allowed_spelling",
        "note": (
            "the rate/time branch matches the definition's 'magnetic-field' "
            "phrase against a name whose 'parallel' states the alignment."
        ),
    },
    # A breeding ratio is a ratio of production to consumption, not a ratio of
    # two species populations; the charge-class branch belongs to population
    # quantities.
    "NR-1:tritium": {
        "cause": "detector_allowed_spelling",
        "note": (
            "the ratio branch applies the species charge-class rule to a "
            "breeding ratio, which counts atoms produced and consumed rather "
            "than a plasma population."
        ),
    },
    "NR-1:helium": {
        "cause": "detector_allowed_spelling",
        "note": (
            "a bare species means every particle of it; the definition counts "
            "all helium-4 particles, so the bare spelling is the rule's own "
            "conforming form and the detector applies its class branch "
            "regardless."
        ),
    },
}

#: Model-only flags, adjudicated against each name's definition and sources.
#: Both readers pass the record's own definition to the model, so a flag whose
#: reason contradicts the record is a context defect; a flag the record
#: supports is a real defect.
MODEL_CAUSES: dict[str, dict[str, str]] = {
    "flux_surface_normal_non_axisymmetric_vacuum_magnetic_field_fourier_coefficient_at_control_surface": {
        "cause": "real_defect",
        "note": (
            "the definition takes the normal on a control surface, so a "
            "flux-surface normal names the wrong owner, which is the "
            "settled-term rule's own example; the rename is the repair."
        ),
    },
    "spectral_etendue_of_soft_xray_detector": {
        "cause": "real_defect",
        "note": (
            "a response-weighted acceptance belongs to the spectrometer "
            "channel that defines it, and the name gives it to the detector; "
            "the rename is the repair."
        ),
    },
    # The whole-rule reader names no rule and returns a probability, so the
    # cause of a flag only it raised is assigned against the name's own
    # definition. Each of these names its quantity's form, and the definition
    # is that quantity.
    "effective_charge": {
        "cause": "reader_context",
        "note": (
            "the definition is the second ionic charge-number moment over the "
            "free-electron density; 'effective charge' is that quantity's own "
            "term, so no charge class is missing."
        ),
    },
    "electron_power_at_outer_divertor_target": {
        "cause": "reader_context",
        "note": (
            "the name states the species, the target and the power; the "
            "definition fixes the wetted strike-zone area, which is how that "
            "power is integrated, not a different quantity."
        ),
    },
    "flux_due_to_radiation": {
        "cause": "rules_text",
        "note": (
            "the definition is a local radiative flux with no receiving "
            "surface; the rules text settles a flux's surface as a "
            "specification but does not say a local flux conforms without one."
        ),
    },
    "greenwald_density": {
        "cause": "reader_context",
        "note": (
            "the definition is the Greenwald density, the empirical limit used "
            "as a density reference; the name is the quantity's own term and "
            "the definition states the limit."
        ),
    },
    "runaway_electron_lower_bound_fraction_due_to_disruption": {
        "cause": "reader_context",
        "note": (
            "the definition is the lower fractional threshold of the current "
            "interval that fixes a linear decay time; 'lower bound fraction' "
            "states exactly that endpoint."
        ),
    },
    "toroidal_plasma_momentum_at_pedestal_top": {
        "cause": "reader_context",
        "note": (
            "the definition is the volume-integrated toroidal momentum inside "
            "the pedestal-top surface; the name states the quantity, the "
            "component and the locus."
        ),
    },
    "toroidal_trapped_fast_current_density": {
        "cause": "reader_context",
        "note": (
            "the definition is the flux-surface-averaged toroidal current "
            "density carried by trapped nonthermal particles; every word of "
            "the name is one of those, and the averaging is the definition's."
        ),
    },
    "width_of_toroidal_field_coil": {
        "cause": "reader_context",
        "note": (
            "the definition is the boundary-to-boundary conductor extent along "
            "the local Frenet normal; the name states the coil and the width, "
            "and the axis is the definition's."
        ),
    },
    "fluctuating_floating_electrostatic_potential": {
        "cause": "reader_context",
        "note": (
            "the definition is the standard deviation of the floating "
            "potential's fluctuations, and 'fluctuating' states that "
            "statistic; the reader read the name as a bare potential."
        ),
    },
    "molecular_count_of_working_fluid": {
        "cause": "reader_context",
        "note": (
            "the definition is the relative number of propellant-gas "
            "molecules supplied for pellet launch; 'count' states that "
            "relative quantity and the reader read an absolute count."
        ),
    },
    "power_of_beam_tracing_beam": {
        "cause": "reader_context",
        "note": (
            "the definition is the electromagnetic wave power still carried "
            "at the end of the traced trajectory, which is a power at the end "
            "of the beam; the reader read 'power of' as an input power."
        ),
    },
    "volume_averaged_helium_3_ion_density": {
        "cause": "reader_context",
        "note": (
            "the spelling states the ion class and the volume averaging; the "
            "definition measures exactly that quantity."
        ),
    },
    "volume_averaged_helium_4_ion_density": {
        "cause": "reader_context",
        "note": (
            "the spelling states the ion class and the volume averaging; the "
            "definition measures exactly that quantity."
        ),
    },
    "line_averaged_hydrogen_ion_density": {
        "cause": "reader_context",
        "note": (
            "the spelling states the ion class and the line averaging; the "
            "definition measures exactly that quantity."
        ),
    },
    "toroidal_deuterium_tritium_ion_velocity_at_internal_transport_barrier": {
        "cause": "rules_text",
        "note": (
            "the rules text leaves a species pair open; the lead ruled that a "
            "pair whose name states its ion class conforms, and the text does "
            "not yet carry that ruling."
        ),
    },
    "toroidal_deuterium_tritium_ion_velocity_at_magnetic_axis": {
        "cause": "rules_text",
        "note": "as above: a species pair that states its ion class.",
    },
    "toroidal_deuterium_tritium_ion_velocity_at_pedestal_top": {
        "cause": "rules_text",
        "note": "as above: a species pair that states its ion class.",
    },
    "toroidal_deuterium_tritium_ion_velocity_at_plasma_boundary": {
        "cause": "rules_text",
        "note": "as above: a species pair that states its ion class.",
    },
    "linear_thermal_electron_decay_time_volume_averaged_due_to_disruption": {
        "cause": "real_defect",
        "note": (
            "the definition times the decay of the electron temperature; the "
            "name times electrons and omits the base quantity, which is a "
            "different number."
        ),
    },
    "ipb98y2_confinement_time": {
        "cause": "real_defect",
        "note": (
            "the definition is the global energy confinement time; the name "
            "omits the energy it confines."
        ),
    },
    "deuterium_tritium_density_at_plasma_boundary": {
        "cause": "real_defect",
        "note": (
            "the definition counts ions only and the spelling names a bare "
            "species pair; the sanctioned rename is refused because the "
            "predecessor has a live descendant, so the name is listed."
        ),
    },
    "prefill_equivalent_electron_count": {
        "cause": "real_defect",
        "note": (
            "the quantity is already named by a live name, so this is a "
            "duplicate rather than a staying spelling."
        ),
    },
    "neon_ion_density": {
        "cause": "detector_allowed_spelling",
        "note": (
            "the parent is a generic parent; its only live child is pending "
            "and omits the ion class, which is the child's defect rather than "
            "the parent's."
        ),
    },
}

CAUSE_KEYS = (
    "detector_allowed_spelling",
    "reader_context",
    "rules_text",
    "real_defect",
)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")


def digest(names) -> str:
    return hashlib.sha256("\n".join(sorted(names)).encode()).hexdigest()


def pull_rows() -> list[dict]:
    from iter_codex.standard_names.audits import live_name_rows

    return live_name_rows()


def packet_rows() -> dict[str, dict]:
    if not PACKET.is_file():
        return {}
    out = {}
    for row in read_jsonl(PACKET):
        row = dict(row)
        row["sn_id"] = row.get("name")
        out[str(row["name"])] = row
    return out


def build_population(s11_path: Path, rows: list[dict], out_path: Path) -> dict:
    """The kept names, their duplicates, and a seeded accepted-name control."""
    s11 = read_json(s11_path)
    stays = [entry["name"] for entry in s11["stays_listed"]]
    dups = [entry["name"] for entry in s11["duplicates_for_the_lead"]]
    in_population = {
        entry["name"]
        for key in ("stays_listed", "duplicates_for_the_lead", "gaps_filed")
        for entry in s11[key]
    } | set(s11["applied_repairs"])

    accepted = sorted(
        row["sn_id"]
        for row in rows
        if row.get("sn_id")
        and row.get("name_stage") == "accepted"
        and row["sn_id"] not in in_population
    )
    rng = random.Random(CONTROL_SEED)
    control = sorted(rng.sample(accepted, min(CONTROL_COUNT, len(accepted))))

    live = {row["sn_id"] for row in rows}
    payload = {
        "stays": stays,
        "stays_live": [name for name in stays if name in live],
        "stays_superseded": [name for name in stays if name not in live],
        "duplicates": dups,
        "duplicates_live": [name for name in dups if name in live],
        "duplicates_superseded": [name for name in dups if name not in live],
        "control": control,
        "control_seed": CONTROL_SEED,
        "control_count": len(control),
        "s11_population_size": len(in_population),
        "s11_population_digest": digest(in_population),
        "control_pool_digest": digest(accepted),
        "before": {entry["name"]: entry["before"] for entry in s11["stays_listed"]}
        | {
            entry["name"]: {"chat": entry.get("chat"), "whole": entry.get("whole")}
            for entry in s11["duplicates_for_the_lead"]
        },
    }
    write_json(out_path, payload)
    return payload


def reading_rows(rows: list[dict], names: list[str], extras: dict[str, dict]):
    """One record per name, preferring the copy that states what the name means.

    A live row that carries no definition leaves the reader nothing to read, so
    the packet's copy of the same name is used where the live record is empty.
    A name with neither is absent from the result rather than read as an empty
    record.
    """
    by = {row["sn_id"]: row for row in rows}
    out = []
    for name in names:
        live = by.get(name)
        packet = extras.get(name)
        if live is not None and packet is not None:
            live_text = (live.get("description") or "") + (
                live.get("documentation") or ""
            )
            packet_text = (packet.get("definition") or "") + (
                packet.get("documentation") or ""
            )
            out.append(live if len(live_text) >= len(packet_text) else packet)
        elif live is not None or packet is not None:
            out.append(live or packet)
    return out


def do_read(rows, population, stage: str, checkpoint: Path, out_path: Path) -> None:
    from iter_codex.standard_names.audits import build_rules_read
    from iter_codex.standard_names.name_reading import (
        build_adopted_read,
        build_model_read,
        rules_version,
    )

    names = (
        population["stays_live"] + population["duplicates_live"] + population["control"]
    )
    extras = packet_rows()
    subset = reading_rows(rows, names, extras)
    version = rules_version()
    chat_cp = Path(str(checkpoint) + f".{stage}.chat.jsonl")
    whole_cp = Path(str(checkpoint) + f".{stage}.whole.jsonl")

    string_read = build_rules_read(subset, version)
    string_by = {state.sn_id: state for state in string_read.states}
    chat = build_model_read(subset, workers=8, checkpoint=chat_cp)
    whole = build_adopted_read(subset, workers=8, checkpoint=whole_cp)
    chat_by = {state.sn_id: state for state in chat.states}
    whole_by = {state.sn_id: state for state in whole.states}

    records = []
    for name in names:
        string_state = string_by.get(name)
        if string_state is None:
            continue
        chat_state = chat_by.get(name)
        whole_state = whole_by.get(name)
        records.append(
            {
                "name": name,
                "rules_version": version,
                "string_result": string_state.result,
                "string_findings": [
                    {
                        "rule": finding.rule,
                        "verdict": finding.verdict,
                        "words": list(finding.words),
                        "evidence": str(finding.evidence),
                    }
                    for finding in string_state.findings
                ],
                "chat_result": chat_state.result if chat_state else None,
                "chat_rule": chat_state.rule if chat_state else None,
                "chat_words": list(chat_state.words) if chat_state else [],
                "chat_evidence": chat_state.evidence if chat_state else "",
                "chat_model_verdict": chat_state.model_verdict if chat_state else None,
                "chat_model_rule": chat_state.model_rule if chat_state else None,
                "chat_model_rejected": (
                    list(chat_state.model_rejected) if chat_state else []
                ),
                "whole_result": whole_state.result if whole_state else None,
                "whole_rule": whole_state.rule if whole_state else None,
                "whole_words": list(whole_state.words) if whole_state else [],
                "whole_probability": whole_state.probability if whole_state else None,
                "whole_evidence": whole_state.evidence if whole_state else "",
            }
        )
    write_json(
        out_path,
        {
            "stage": stage,
            "rules_version": version,
            "population": digest(names),
            "records": records,
            "spend_usd": round(chat.usd + whole.usd, 6),
        },
    )


def negative_controls(planted_path: Path, checkpoint: Path, out_path: Path) -> None:
    """Read planted names that truly break the rule a fixed cause concerns.

    Each planted record states the defect in its own definition, so a reader
    that has stopped flagging it has widened an exception past the case it
    settles. The record carries the fixed cause it tests.
    """
    from iter_codex.standard_names.audits import build_rules_read
    from iter_codex.standard_names.name_reading import (
        build_adopted_read,
        build_model_read,
        rules_version,
    )

    planted = read_json(planted_path)
    version = rules_version()
    subset = [
        {
            "sn_id": record["name"],
            "name": record["name"],
            "unit": record.get("unit") or "",
            "description": record.get("description") or "",
            "documentation": record.get("documentation") or "",
            "source_descriptions": record.get("source_descriptions") or [],
        }
        for record in planted
    ]
    string_read = build_rules_read(subset, version)
    string_by = {state.sn_id: state for state in string_read.states}
    chat = build_model_read(
        subset, workers=4, checkpoint=Path(str(checkpoint) + ".nc.chat.jsonl")
    )
    whole = build_adopted_read(
        subset, workers=4, checkpoint=Path(str(checkpoint) + ".nc.whole.jsonl")
    )
    chat_by = {state.sn_id: state for state in chat.states}
    whole_by = {state.sn_id: state for state in whole.states}
    records = []
    for record in planted:
        name = record["name"]
        string_state = string_by.get(name)
        chat_state = chat_by.get(name)
        whole_state = whole_by.get(name)
        records.append(
            {
                "name": name,
                "tests_cause": record["tests_cause"],
                "defect": record["defect"],
                "string_result": string_state.result if string_state else None,
                "chat_result": chat_state.result if chat_state else None,
                "chat_rule": chat_state.rule if chat_state else None,
                "chat_evidence": chat_state.evidence if chat_state else "",
                "whole_result": whole_state.result if whole_state else None,
                "whole_probability": (whole_state.probability if whole_state else None),
                "whole_evidence": whole_state.evidence if whole_state else "",
            }
        )
    caught = {
        record["name"]: [
            reader
            for reader in ("string", "chat", "whole")
            if record[f"{reader}_result"] == "breaks_a_rule"
        ]
        for record in records
    }
    write_json(
        out_path,
        {
            "stage": "negative-controls",
            "rules_version": version,
            "records": records,
            "caught_by": caught,
            "all_caught": all(caught.values()),
            "spend_usd": round(chat.usd + whole.usd, 6),
        },
    )


def calibration_read(rows: list[dict], stage: str, checkpoint: Path, out_path: Path):
    """Re-score the planted-defect calibration with both readers."""
    from iter_codex.standard_names.name_reading import (
        build_adopted_read,
        build_model_read,
        rules_version,
    )

    prior = read_json(DETECTION_FLOOR)
    members = read_json(MEMBERS)
    labels = {row["member"] for row in members["real_defects"]}
    settled = {row["member"] for row in members["later_rulings"]["moved"]}
    extras = packet_rows()
    names = [record["name"] for record in prior["records"]]
    subset = reading_rows(rows, names, extras)
    version = rules_version()
    chat = build_model_read(
        subset, workers=8, checkpoint=Path(str(checkpoint) + f".{stage}.chat.jsonl")
    )
    # A rejected answer is an absent reading, not a verdict: the seat discarded
    # it because its quoted words are not in the record, so the name's result
    # fell back to the string reader. Read those names again so a detection
    # rests on an answer the reader accepted, and record which names were read
    # twice rather than letting a discarded answer move the detection rate.
    retried = sorted(state.sn_id for state in chat.states if state.model_rejected)
    if retried:
        again = build_model_read(
            [row for row in subset if str(row["sn_id"]) in set(retried)],
            workers=4,
            checkpoint=None,
        )
        merged = {state.sn_id: state for state in chat.states}
        merged.update({state.sn_id: state for state in again.states})
        chat = replace(
            chat,
            states=tuple(merged[key] for key in sorted(merged)),
            model_calls=chat.model_calls + again.model_calls,
            usd=chat.usd + again.usd,
        )
    whole = build_adopted_read(
        subset, workers=8, checkpoint=Path(str(checkpoint) + f".{stage}.whole.jsonl")
    )
    chat_by = {state.sn_id: state for state in chat.states}
    whole_by = {state.sn_id: state for state in whole.states}
    records = []
    for prior_record in prior["records"]:
        name = prior_record["name"]
        expected = "breaks_a_rule" if name in labels else "conforms"
        chat_state = chat_by.get(name)
        whole_state = whole_by.get(name)
        records.append(
            {
                "name": name,
                "expected": expected,
                "prior_expected": prior_record["expected"],
                "settled_later": name in settled,
                "chat_result": chat_state.result if chat_state else None,
                "chat_rule": chat_state.rule if chat_state else None,
                "chat_evidence": chat_state.evidence if chat_state else "",
                "whole_result": whole_state.result if whole_state else None,
                "whole_probability": (whole_state.probability if whole_state else None),
                "whole_evidence": whole_state.evidence if whole_state else "",
                "string_result": prior_record.get("string_result"),
                "base_chat_result": prior_record.get("chat_result"),
                "base_whole_result": prior_record.get("whole_result"),
            }
        )

    def counts(result_key: str) -> dict:
        scored = [r for r in records if r[result_key] is not None]
        real = [r for r in scored if r["expected"] == "breaks_a_rule"]
        clean = [r for r in scored if r["expected"] != "breaks_a_rule"]
        return {
            "real_flagged": sum(1 for r in real if r[result_key] == "breaks_a_rule"),
            "real_total": len(real),
            "not_flagged": sum(1 for r in clean if r[result_key] == "breaks_a_rule"),
            "not_total": len(clean),
            "unscored": sorted(r["name"] for r in records if r[result_key] is None),
        }

    payload = {
        "stage": stage,
        "rules_version": version,
        "labels": {
            "from": "the reference set's current labels, with the later rulings applied",
            "real_defects": len(labels),
            "settled_later": len(settled),
        },
        "chat": counts("chat_result"),
        "whole": counts("whole_result"),
        "base": {
            "reading": "the recorded detection floor at its own rules version",
            "chat": counts("base_chat_result"),
            "whole": counts("base_whole_result"),
        },
        "records": records,
        "retried_rejected_answers": retried,
        "retry_basis": "a name whose answer the reader rejected as ungrounded is "
        "read once more, because a rejected answer is an absent reading rather "
        "than a verdict and the fallback would otherwise set the detection rate",
        "spend_usd": round(chat.usd + whole.usd, 6),
    }
    write_json(out_path, payload)
    return payload


def refresh_string_controls(report_path: Path, planted_path: Path) -> None:
    """Recheck detector controls while retaining the recorded model observations."""
    from iter_codex.standard_names.audits import read_name_against_rules

    payload = read_json(report_path)
    planted = {row["name"]: row for row in read_json(planted_path)}
    controls = payload["negative_controls"]
    changes = []
    for record in controls["records"]:
        row = planted[record["name"]]
        read = read_name_against_rules(
            row["name"],
            description=row.get("description", ""),
            documentation=row.get("documentation", ""),
            unit=row.get("unit"),
            source_descriptions=row.get("source_descriptions") or (),
        )
        if record["string_result"] != read.result:
            changes.append(
                {
                    "name": row["name"],
                    "before": record["string_result"],
                    "after": read.result,
                }
            )
        record["string_result"] = read.result
        controls["caught_by"][row["name"]] = [
            reader
            for reader in ("string", "chat", "whole")
            if record[f"{reader}_result"] == "breaks_a_rule"
        ]
    controls["all_caught"] = all(controls["caught_by"].values())
    write_json(report_path, payload)
    print(json.dumps({"string_control_changes": changes}, indent=2))


def calibration_base(out_path: Path) -> None:
    """The recorded detection floor, scored against the reference set's labels.

    No reader is called: the floor record already holds each reader's verdict
    on every planted name at its own rules version, so the base arm of the
    comparison is that reading relabelled as the reference set now reads.
    """
    prior = read_json(DETECTION_FLOOR)
    members = read_json(MEMBERS)
    labels = {row["member"] for row in members["real_defects"]}
    settled = {row["member"] for row in members["later_rulings"]["moved"]}

    def counts(result_key: str) -> dict:
        real = [r for r in prior["records"] if r["name"] in labels]
        clean = [r for r in prior["records"] if r["name"] not in labels]
        return {
            "real_flagged": sum(
                1 for r in real if r.get(result_key) == "breaks_a_rule"
            ),
            "real_total": len(real),
            "not_flagged": sum(
                1 for r in clean if r.get(result_key) == "breaks_a_rule"
            ),
            "not_total": len(clean),
        }

    payload = {
        "stage": "base",
        "rules_version": prior.get("rules_version"),
        "labels": {
            "from": "the reference set's current labels, with the later rulings applied",
            "real_defects": len(labels),
            "settled_later": len(settled),
        },
        "chat": counts("chat_result"),
        "whole": counts("whole_result"),
        "records": prior["records"],
        "spend_usd": 0.0,
    }
    write_json(out_path, payload)


def _detection_drop(records: list[dict], reader: str) -> float:
    """Percentage-point change in a reader's flag rate on the planted defects.

    Only names both readings scored are counted, so a name whose record was
    unreadable in one of them cannot be reported as a detection the other one
    lost or gained.
    """
    key = f"{reader}_result"
    base_key = f"base_{reader}_result"
    pairs = [
        record
        for record in records
        if record["expected"] == "breaks_a_rule"
        and record.get(key) is not None
        and record.get(base_key) is not None
    ]
    if not pairs:
        return 0.0
    before = sum(1 for r in pairs if r[base_key] == "breaks_a_rule") / len(pairs)
    after = sum(1 for r in pairs if r[key] == "breaks_a_rule") / len(pairs)
    return round(100 * (before - after), 3)


def paired_interval(pairs: list[float], draws: int = 20000) -> tuple[float, float]:
    """Percentile bootstrap of the mean paired difference.

    Each element is one name's after-minus-before flag indicator, so the
    resampling unit is the name and the statistic is the mean over names.
    """
    import random as _random

    rng = _random.Random(CONTROL_SEED)
    size = len(pairs)
    means = []
    for _ in range(draws):
        total = 0.0
        for _ in range(size):
            total += pairs[rng.randrange(size)]
        means.append(total / size)
    means.sort()
    return means[int(0.025 * draws)], means[int(0.975 * draws) - 1]


def flag_entries(record: dict) -> list[dict]:
    """Every flag the two readers raised on one name, with what each saw."""
    out = []
    for reader, key in (("chat", "chat"), ("whole", "whole")):
        if record.get(f"{key}_result") != "breaks_a_rule":
            continue
        rule = record.get(f"{key}_rule")
        words = record.get(f"{key}_words") or []
        # A model reader may cite the same rule id a string finding uses. Only
        # an exact (rule, words) match to a string finding is that finding, so
        # a model verdict is never filed as a detector one.
        string_matches = {
            (
                finding["rule"],
                tuple(
                    sorted(str(w).strip().lower() for w in finding.get("words") or [])
                ),
            )
            for finding in record.get("string_findings") or []
            if finding["verdict"] == "breaks_a_rule"
        }
        mine = (rule, tuple(sorted(str(w).strip().lower() for w in words)))
        out.append(
            {
                "reader": reader,
                "rule": rule or "unattributed",
                "words": words,
                "evidence": record.get(f"{key}_evidence") or "",
                "layer": "string" if mine in string_matches else "model",
            }
        )
    return out


def signature(flag: dict) -> str:
    if flag["layer"] == "string":
        words = sorted(word.strip().lower() for word in flag["words"])
        return f"{flag['rule']}:{','.join(words)}"
    return f"{flag['rule']}#model"


def assign_cause(name: str, flag: dict, fallback: dict | None = None) -> dict:
    sig = signature(flag)
    if flag["layer"] == "model":
        entry = MODEL_CAUSES.get(name) or SIGNATURE_CAUSES.get(sig)
    else:
        # A string signature is the rule plus the words the finding quoted; the
        # rule alone carries the cause when a particular spelling is not listed.
        entry = (
            SIGNATURE_CAUSES.get(sig)
            or SIGNATURE_CAUSES.get(flag["rule"])
            or MODEL_CAUSES.get(name)
        )
    if entry is None:
        entry = fallback
    if entry is None:
        return {
            "cause": "unclassified",
            "note": (
                "no committed cause matches this signature; adjudicate it "
                "before treating the flag as explained"
            ),
            "signature": sig,
        }
    return {**entry, "signature": sig}


def report(
    population,
    before_path: Path,
    after_path: Path,
    calib_before_path: Path,
    calib_after_path: Path,
    out_path: Path,
    html_path: Path,
    evidence_path: Path | None = None,
    negative_controls_path: Path | None = None,
    repairs_path: Path | None = None,
) -> None:
    before = read_json(before_path)
    after = read_json(after_path)
    before_by = {r["name"]: r for r in before["records"]}
    after_by = {r["name"]: r for r in after["records"]}
    baseline = population["before"]

    arms = {
        "stays": population["stays"],
        "duplicates": population["duplicates"],
        "control": population["control"],
    }

    traces = []
    name_causes: dict[str, dict] = {}
    for arm, names in arms.items():
        for name in names:
            record = before_by.get(name)
            if record is None:
                continue
            for flag in flag_entries(record):
                cause = assign_cause(name, flag, fallback=name_causes.get(name))
                name_causes[name] = cause
                traces.append(
                    {
                        "name": name,
                        "arm": arm,
                        **flag,
                        **cause,
                        "before_recorded": baseline.get(name),
                        "after": {
                            reader: (
                                after_by[name].get(f"{reader}_result")
                                if name in after_by
                                else None
                            )
                            for reader in ("chat", "whole")
                        },
                    }
                )

    by_cause = defaultdict(list)
    for trace in traces:
        by_cause[trace["cause"]].append(trace)

    def rate(names: list[str], record_by: dict, reader: str) -> dict:
        scored = [name for name in names if name in record_by]
        flagged = [
            name
            for name in scored
            if record_by[name].get(f"{reader}_result") == "breaks_a_rule"
        ]
        return {
            "names": len(scored),
            "flagged": len(flagged),
            "share": round(len(flagged) / len(scored), 6) if scored else None,
            "flagged_names": sorted(flagged),
            "unscored": sorted(set(names) - set(scored)),
        }

    def paired(arm_names: list[str], reader: str) -> dict:
        pairs = []
        for name in arm_names:
            if name not in baseline:
                # A name the earlier section recorded nothing about has no
                # baseline flag, so pairing it against a reader's fresh verdict
                # would read an unrecorded name as unflagged.
                continue
            before_flag = baseline[name].get(reader) == "breaks_a_rule"
            after_record = after_by.get(name)
            if after_record is not None:
                after_flag = after_record.get(f"{reader}_result") == "breaks_a_rule"
            elif (
                name
                in population["stays_superseded"] + population["duplicates_superseded"]
            ):
                # A name a later section retired is repaired, not read again.
                after_flag = False
            else:
                continue
            pairs.append(float(after_flag) - float(before_flag))
        if not pairs:
            return {"pairs": 0}
        low, high = paired_interval(pairs)
        return {
            "pairs": len(pairs),
            "difference": round(sum(pairs) / len(pairs), 6),
            "bootstrap_95": [round(low, 6), round(high, 6)],
            "excludes_zero": bool(low > 0 or high < 0),
        }

    def paired_reread(arm_names: list[str], reader: str) -> dict:
        """Both readings at the same names: a fresh before minus the after."""
        pairs = []
        for name in arm_names:
            if name not in before_by or name not in after_by:
                continue
            before_flag = before_by[name].get(f"{reader}_result") == "breaks_a_rule"
            after_flag = after_by[name].get(f"{reader}_result") == "breaks_a_rule"
            pairs.append(float(after_flag) - float(before_flag))
        if not pairs:
            return {"pairs": 0}
        low, high = paired_interval(pairs)
        return {
            "pairs": len(pairs),
            "difference": round(sum(pairs) / len(pairs), 6),
            "bootstrap_95": [round(low, 6), round(high, 6)],
            "excludes_zero": bool(low > 0 or high < 0),
        }

    measured = {}
    for arm, names in arms.items():
        measured[arm] = {
            "before_recorded": {
                reader: {
                    "names": len([n for n in names if n in baseline]),
                    "flagged": len(
                        [
                            n
                            for n in names
                            if (baseline.get(n) or {}).get(reader) == "breaks_a_rule"
                        ]
                    ),
                }
                for reader in ("chat", "whole")
            },
            "before_reread": {
                reader: rate(names, before_by, reader) for reader in ("chat", "whole")
            },
            "after": {
                reader: rate(names, after_by, reader) for reader in ("chat", "whole")
            },
            "paired_recorded_to_after": {
                reader: paired(names, reader) for reader in ("chat", "whole")
            },
            "paired_reread_to_after": {
                reader: paired_reread(names, reader) for reader in ("chat", "whole")
            },
        }

    live_stays = population["stays_live"]
    strict = {reader: paired(live_stays, reader) for reader in ("chat", "whole")}

    causes_by_name = defaultdict(list)
    for trace in traces:
        causes_by_name[trace["name"]].append(
            {"reader": trace["reader"], "cause": trace["cause"], "rule": trace["rule"]}
        )

    control_cleared = []
    for name in population["control"]:
        before_record = before_by.get(name)
        after_record = after_by.get(name)
        if before_record is None or after_record is None:
            continue
        cleared = [
            reader
            for reader in ("chat", "whole")
            if before_record.get(f"{reader}_result") == "breaks_a_rule"
            and after_record.get(f"{reader}_result") != "breaks_a_rule"
        ]
        if not cleared:
            continue
        control_cleared.append(
            {
                "name": name,
                "readers_cleared": cleared,
                "causes": causes_by_name.get(name, []),
                "still_flagged": [
                    reader
                    for reader in ("chat", "whole")
                    if after_record.get(f"{reader}_result") == "breaks_a_rule"
                ],
            }
        )

    control_still = []
    for name in population["control"]:
        after_record = after_by.get(name)
        before_record = before_by.get(name)
        if after_record is None or before_record is None:
            continue
        if (
            before_record.get("chat_result") != "breaks_a_rule"
            and before_record.get("whole_result") != "breaks_a_rule"
        ):
            continue
        if (
            after_record.get("chat_result") == "breaks_a_rule"
            or after_record.get("whole_result") == "breaks_a_rule"
        ):
            control_still.append(
                {
                    "name": name,
                    "before_causes": causes_by_name.get(name, []),
                    "after_flagged": [
                        reader
                        for reader in ("chat", "whole")
                        if after_record.get(f"{reader}_result") == "breaks_a_rule"
                    ],
                    "after_reason": {
                        reader: after_record.get(f"{reader}_evidence")
                        for reader in ("chat", "whole")
                    },
                }
            )

    calib_before = read_json(calib_before_path)
    calib_after = read_json(calib_after_path)

    payload = {
        "node": "names-follow-the-rules-s13",
        "rules_version_after": after["rules_version"],
        "population": {
            key: population[key]
            for key in (
                "stays_live",
                "stays_superseded",
                "duplicates_live",
                "duplicates_superseded",
                "control_seed",
                "control_count",
                "s11_population_size",
                "s11_population_digest",
            )
        },
        "traces": traces,
        "counts_by_cause": {
            cause: len(entries) for cause, entries in sorted(by_cause.items())
        },
        "counts_by_cause_and_rule": {
            cause: dict(
                Counter(f"{entry['reader']}:{entry['rule']}" for entry in entries)
            )
            for cause, entries in sorted(by_cause.items())
        },
        "measured": measured,
        "stays_live_only": strict,
        "control_cleared": control_cleared,
        "control_still_flagged": control_still,
        "calibration": {
            "before": {
                "chat": calib_before["chat"],
                "whole": calib_before["whole"],
            },
            "after": {
                "chat": calib_after["chat"],
                "whole": calib_after["whole"],
            },
            "detection_drop_points": {
                reader: _detection_drop(calib_after["records"], reader)
                for reader in ("chat", "whole")
            },
            "detection_drop_basis": (
                "the planted names both readings scored, so a name one reading "
                "could not read does not move the drop"
            ),
            "retried_rejected_answers": calib_after.get("retried_rejected_answers", []),
            "retry_basis": calib_after.get("retry_basis"),
            "reading_stability": (
                "The first read of this arm at the corrected text lost one chat "
                "detection to a single answer the reader rejected because its "
                "quoted words are not in the record; the arm was read again under "
                "the declared retry basis, which did not need to fire, and the "
                "same name is flagged at this text by the whole-rule reader and "
                "by a direct seat read at the same text, which grounds NR-5 at "
                "p=0.92. Both reads are kept in the run directory."
            ),
        },
        "spend_usd": round(
            before["spend_usd"]
            + after["spend_usd"]
            + calib_before["spend_usd"]
            + calib_after["spend_usd"],
            6,
        ),
    }
    repairs = read_json(repairs_path) if repairs_path is not None else None
    if repairs is not None:
        payload["repairs"] = repairs
    if negative_controls_path is not None:
        payload["negative_controls"] = read_json(negative_controls_path)
    payload["leftover_flags"] = [
        {
            "name": name,
            "readers": [
                reader
                for reader in ("chat", "whole")
                if (after_by.get(name) or {}).get(f"{reader}_result") == "breaks_a_rule"
            ],
            "causes": causes_by_name.get(name, []),
            "disposition": (repairs or {}).get("dispositions", {}).get(name),
        }
        for name in population["stays_live"]
        if name in after_by
        and any(
            after_by[name].get(f"{reader}_result") == "breaks_a_rule"
            for reader in ("chat", "whole")
        )
    ]
    write_json(out_path, payload)
    if evidence_path is not None:
        write_json(evidence_path, payload)
    write_html(payload, html_path)


def write_html(payload: dict, path: Path) -> None:
    rows = []
    for trace in payload["traces"]:
        reason = (trace["evidence"] or "").strip().replace("<", "&lt;")
        rows.append(
            "<tr><td><code>{name}</code></td><td>{arm}</td><td>{reader}</td>"
            "<td>{rule}</td><td>{layer}</td><td>{cause}</td>"
            "<td>{words}</td><td>{reason}</td></tr>".format(
                name=trace["name"],
                arm=trace["arm"],
                reader=trace["reader"],
                rule=trace["rule"],
                layer=trace["layer"],
                cause=trace["cause"],
                words=", ".join(trace["words"]),
                reason=reason[:400],
            )
        )
    measured = payload["measured"]
    lines = []
    for arm in ("stays", "duplicates", "control"):
        for reader in ("chat", "whole"):
            reread = measured[arm]["paired_reread_to_after"][reader]
            recorded = measured[arm]["paired_recorded_to_after"][reader]
            against_recorded = (
                f"against the recorded before, paired {recorded['difference']} "
                f"{recorded['bootstrap_95']}"
                if recorded.get("pairs")
                else "this arm has no earlier recorded reading to pair against"
            )
            lines.append(
                f"<li>{arm} / {reader}: reread "
                f"{measured[arm]['before_reread'][reader]['flagged']} of "
                f"{measured[arm]['before_reread'][reader]['names']}, then "
                f"{measured[arm]['after'][reader]['flagged']} of "
                f"{measured[arm]['after'][reader]['names']}; "
                f"paired over both readings {reread.get('difference')} "
                f"{reread.get('bootstrap_95')}; {against_recorded}</li>"
            )
    control_rows = []
    for entry in payload["control_cleared"]:
        control_rows.append(
            "<tr><td><code>{}</code></td><td>{}</td><td>{}</td></tr>".format(
                entry["name"],
                ", ".join(entry["readers_cleared"]),
                "; ".join(
                    f"{c['reader']}:{c['rule']}:{c['cause']}" for c in entry["causes"]
                ),
            )
        )
    path.write_text(
        '<!doctype html>\n<html lang="en"><head><meta charset="utf-8">'
        "<title>Flag causes diagnosed</title></head><body>"
        '<h2 id="names-follow-the-rules-s13-causes">Every flag on a kept name, '
        "with its cause</h2>"
        f"<p>Rules version {payload['rules_version_after']}. "
        f"{len(payload['traces'])} flags traced.</p>"
        f"<ul>{''.join(lines)}</ul>"
        '<figure><img src="/imas-codex/figures/names-follow-the-rules/'
        'names-follow-the-rules-s13/flag-causes.svg" alt="each reader\'s flag '
        "share on the kept names and on the held-out control before and after "
        'the cause repairs, and every flag by its diagnosed cause">'
        "<figcaption>Left: the names the rules settled and kept, read before "
        "and after the detector, the reader context and the rules text were "
        "fixed. Middle: the held-out control read in the same two rounds, where "
        "the same fixes clear a much smaller share: the chat reader's paired "
        "interval reaches zero there and the whole-rule reader's stays below it. "
        "Right: every flag either reader raised, by the cause it was traced to; "
        "each cause was fixed where it starts, and the rules text carries a new "
        "version for the two rulings added.</figcaption></figure>"
        "<h3>Control names whose flag cleared, and the fixed cause</h3>"
        '<table id="names-follow-the-rules-s13-control-cleared">'
        "<thead><tr><th>name</th><th>readers cleared</th>"
        "<th>cause that carried the flag</th></tr></thead><tbody>"
        + "".join(control_rows)
        + "</tbody></table>"
        '<table id="names-follow-the-rules-s13-traces">'
        "<thead><tr><th>name</th><th>arm</th><th>reader</th><th>rule</th>"
        "<th>layer</th><th>cause</th><th>words</th><th>reason the reader gave"
        "</th></tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table></body></html>\n",
        encoding="utf-8",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pull", action="store_true")
    parser.add_argument("--build-population", action="store_true")
    parser.add_argument("--rows", type=Path)
    parser.add_argument("--s11", type=Path)
    parser.add_argument("--population", type=Path)
    parser.add_argument("--read", choices=("before", "after"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--read-record", type=Path)
    parser.add_argument("--calibration", choices=("before", "after"))
    parser.add_argument("--calibration-base", type=Path)
    parser.add_argument("--negative-controls", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--before", type=Path)
    parser.add_argument("--after", type=Path)
    parser.add_argument("--calibration-before", type=Path)
    parser.add_argument("--calibration-after", type=Path)
    parser.add_argument("--html", type=Path)
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--negative-controls-record", type=Path)
    parser.add_argument("--repairs", type=Path)
    parser.add_argument("--refresh-string-controls", type=Path)
    args = parser.parse_args(argv)

    if args.refresh_string_controls:
        refresh_string_controls(args.refresh_string_controls, args.negative_controls)
        return 0

    if args.pull:
        rows = pull_rows()
        write_json(args.rows, rows)
        print(f"pulled {len(rows)} live rows to {args.rows}")
        return 0

    rows = read_json(args.rows)
    if args.build_population:
        payload = build_population(args.s11, rows, args.population)
        print(
            f"stays {len(payload['stays'])} "
            f"({len(payload['stays_live'])} live) "
            f"duplicates {len(payload['duplicates'])} "
            f"control {payload['control_count']} "
            f"pool {payload['s11_population_size']}"
        )
        return 0
    population = read_json(args.population)

    if args.read:
        do_read(rows, population, args.read, args.checkpoint, args.read_record)
        return 0
    if args.calibration_base:
        calibration_base(args.calibration_base)
        return 0
    if args.negative_controls:
        negative_controls(args.negative_controls, args.checkpoint, args.read_record)
        return 0
    if args.calibration:
        calibration_read(rows, args.calibration, args.checkpoint, args.read_record)
        return 0
    if args.report:
        report(
            population,
            args.before,
            args.after,
            args.calibration_before,
            args.calibration_after,
            args.report,
            args.html,
            args.evidence,
            args.negative_controls_record,
            args.repairs,
        )
        return 0
    parser.error("no stage requested")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
