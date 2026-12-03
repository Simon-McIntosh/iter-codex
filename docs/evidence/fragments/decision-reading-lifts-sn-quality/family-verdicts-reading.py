"""Measure the two family readers on a blind family sample and adopt one.

A family is the live children of one parent name. Three questions are asked of
it, each answered yes or no: whether every member measures the family's one
quantity, whether the members share one spelling pattern, and whether the
members share one description template. A family is inconsistent when any
answer is no.

Two forms are measured on the same sample. The current form is the family
consistency stage in ``iter_codex.standard_names.family_consistency`` as it
stands, ``read_family_with_model``: its fixed detector classes and its model
reader together answer the quantity and spelling verdicts, and neither has a
class for a description template. The decision form is one question over the
whole family, returning the three verdicts with a confidence and the outlying
members.

The sample is drawn in three seeded strata so the harness scores every arm out
of sample by fitting the threshold on one seed and testing on the others. The
labels are a blind hand read of the packet, recorded with the packet's digest
before either arm runs.

Subcommands:

``packet``   Draw the sample and write the blind packet. No arm output is in it.
``labels``   Write the empty label template beside the packet.
``measure``  Score both forms on the sample, per verdict and combined.
``read-all`` Read every live family with the adopted form.
``controls`` Plant one family per verdict and record whether the adopted form
             flags it on that verdict.
``verify``   Re-check the committed record without the graph or the model.

Nothing here writes to the graph. The measurement calls the local model seat
``sn-family-consistency``; its cost is recorded beside the recorded spend.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[3]
RUN_DIR = Path(
    "/home/ITER/mcintos/.config/reckon/crew/runs/"
    "r-20261203T165222580206-decision-reading-lifts-sn-quality-s7"
)

#: The packet is about 380 kB, above the size a single repository data file may
#: reach, so it is written to the run directory. The repository copy is used when
#: one exists, which keeps the record reproducible from a checkout that carries it.
PACKET = ROOT / "family-verdicts-packet.json"
if not PACKET.exists():
    PACKET = RUN_DIR / "family-verdicts-packet.json"
LABELS = ROOT / "family-verdicts-labels.json"
RECORD = ROOT / "family-verdicts-reading.json"
CONTROLS = ROOT / "family-verdicts-controls.json"
NEGATIVE_LOG = ROOT / "family-verdicts-negative-control.log"
RAW_READ = RUN_DIR / "family-verdicts-read-all.json"
#: One line per finished family, appended as the reads complete, so a run that
#: is stopped part-way loses only the families still in flight and the next
#: start resumes rather than repeating the spend.
READ_CHECKPOINT = RAW_READ.with_name("family-verdicts-read-all.partial.jsonl")

#: The three draw strata. Every family is drawn once, into one stratum, and the
#: harness fits its threshold on each stratum in turn and tests on the others.
SEEDS: tuple[int, ...] = (20261210, 20261211, 20261212)
PER_SEED = 22
#: The master seed the stratified draw is shuffled with, recorded in the packet.
DRAW_SEED = 20261209
#: Reads per family for the decision form. Two reads are unioned, so a defect
#: one read finds is not lost to a single unlucky answer.
READS = 2
#: The model reader's seat, restated from the library so the record names it.
MODEL_SEAT = "sn-family-consistency"
#: Concurrent reads. The local lane serves several requests at once; a family's
#: reads are independent, so the pool only shortens wall time.
WORKERS = 6

LABEL_PROVENANCE = (
    "blind hand read by the node worker from the packet's own fields only, "
    "before either arm ran; the packet digest is recorded beside the labels"
)

_MEMBER_FIELDS = ("id", "description", "documentation", "unit")


# ---------------------------------------------------------------------------
# Reading the live families
# ---------------------------------------------------------------------------


def live_parents(gc: Any) -> list[dict[str, Any]]:
    """Every live parent and how many live children it has."""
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
    """Build the graph's families for *parents*, whole, in one pass."""
    from iter_codex.standard_names.family_consistency import (
        families_from_rows,
        group_families,
    )

    rows = group_families(parents, gc)
    return {family.parent: family for family in families_from_rows(rows, gc)}


def family_item(family: Any, item: int, seed: int) -> dict[str, Any]:
    """One packet item: the family's own fields and nothing the arms produce."""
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


def family_from_item(item: dict[str, Any]) -> Any:
    """Rebuild the library's Family from a packet item."""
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


def digest(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


# ---------------------------------------------------------------------------
# The packet and the labels
# ---------------------------------------------------------------------------


def draw_packet(gc: Any) -> dict[str, Any]:
    """Draw the stratified sample and write the blind packet."""
    parents = live_parents(gc)
    multi = [row["parent"] for row in parents if row["members"] > 1]
    singleton = [row["parent"] for row in parents if row["members"] == 1]
    pool = sorted(multi)
    random.Random(DRAW_SEED).shuffle(pool)
    wanted = len(SEEDS) * PER_SEED
    if len(pool) < wanted:
        raise SystemExit(
            f"the live catalog holds {len(pool)} multi-member families, "
            f"fewer than the {wanted} the sample needs"
        )
    chosen = [(pool[index], SEEDS[index // PER_SEED]) for index in range(wanted)]
    families = read_families(gc, [parent for parent, _ in chosen])
    items = [
        family_item(families[parent], index, seed)
        for index, (parent, seed) in enumerate(chosen, 1)
    ]
    packet = {
        "schema": "imas-codex.family-verdicts/1/blind-packet",
        "drawn_at": datetime.now(UTC).isoformat(),
        "draw_seed": DRAW_SEED,
        "strata": list(SEEDS),
        "per_seed": PER_SEED,
        "sample_size": len(items),
        "population": {
            "live_parents": len(parents),
            "multi_member": len(multi),
            "single_member": len(singleton),
        },
        "excluded": (
            "single-member families were not drawn: a family of one has nothing "
            "to compare, so all three verdicts are true by construction"
        ),
        "digest": digest(items),
        "items": items,
    }
    PACKET.write_text(json.dumps(packet, indent=1) + "\n")
    print(
        f"packet: {len(items)} families from {len(multi)} multi-member "
        f"({len(parents)} live) digest {packet['digest'][:16]}"
    )
    return packet


def write_label_template() -> None:
    """Write the empty label template beside the packet, unless labels exist."""
    if LABELS.exists():
        print(f"labels already exist at {LABELS}; not overwritten")
        return
    packet = json.loads(PACKET.read_text())
    template = {
        "schema": {"reader": "hand", "verdicts": ["quantity", "spelling", "template"]},
        "packet_digest": packet["digest"],
        "status": "unread",
        "items": [
            {
                "item": item["item"],
                "family": item["family"],
                "quantity": None,
                "spelling": None,
                "template": None,
                "note": "",
            }
            for item in packet["items"]
        ],
    }
    LABELS.write_text(json.dumps(template, indent=1) + "\n")
    print(f"label template written to {LABELS}")


def load_packet() -> dict[str, Any]:
    return json.loads(PACKET.read_text())


def load_labels(packet: dict[str, Any]) -> dict[str, Any]:
    labels = json.loads(LABELS.read_text())
    if labels.get("packet_digest") != packet["digest"]:
        raise SystemExit(
            "labels were read against a different packet: "
            f"{labels.get('packet_digest')} != {packet['digest']}"
        )
    return labels


# ---------------------------------------------------------------------------
# The two arms
# ---------------------------------------------------------------------------


def _read_one(item: dict[str, Any]) -> tuple[dict[str, float], float]:
    from iter_codex.standard_names.family_consistency import read_family_verdicts

    answer, _calls, usd = read_family_verdicts(family_from_item(item), reads=READS)
    per_verdict = answer.inconsistent_probability()
    per_verdict["combined"] = max(per_verdict.values())
    return per_verdict, usd


def read_model(packet: dict[str, Any]) -> tuple[list[dict[str, float]], float]:
    """Read every sampled family with the decision form, in order."""
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        outcomes = list(pool.map(_read_one, packet["items"]))
    return [score for score, _ in outcomes], sum(usd for _, usd in outcomes)


def _read_stage_one(
    item: dict[str, Any],
) -> tuple[dict[str, float | None], float]:
    from iter_codex.standard_names.family_consistency import (
        read_family_with_model,
        verdicts_from_flags,
    )

    result = read_family_with_model(family_from_item(item))
    derived = verdicts_from_flags(result)
    answered = [score for score in derived.values() if score is not None]
    derived["combined"] = max(answered) if answered else None
    return derived, result.usd


def read_current_stage(
    packet: dict[str, Any],
) -> tuple[list[dict[str, float | None]], float]:
    """Read every sampled family with the existing stage in its current form.

    The stage is the rule pass and its model reader together, so this arm
    scores both of them, as the stage runs today, rather than the rule
    pre-filter alone.
    """
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        outcomes = list(pool.map(_read_stage_one, packet["items"]))
    return [score for score, _ in outcomes], sum(usd for _, usd in outcomes)


def _by_verdict(
    scores: list[dict[str, float | None]], verdict: str
) -> tuple[float | None, ...]:
    return tuple(row[verdict] for row in scores)


def adopt(results: dict[str, Any]) -> dict[str, Any]:
    """Adopt the arm with the higher combined detection-curve area.

    The harness orders each pair as the arms were given and reports the later
    arm minus the earlier one, so the recorded pair is reversed when the
    earlier arm wins. The recorded difference is always the adopted arm minus
    the one it was measured against.
    """
    pair = next(
        item
        for item in results["combined"]["paired_differences"]
        if set(item["arms"]) == {"current-stage", "decision-reader"}
    )
    areas = {
        arm["arm"]: arm["area"]["value"] for arm in results["combined"]["arms"].values()
    }
    form = max(areas, key=areas.get)
    against = pair["arms"][0] if pair["arms"][1] == form else pair["arms"][1]
    if pair["arms"][1] == form:
        difference, interval = pair["difference"], list(pair["interval"])
    else:
        difference = -pair["difference"]
        interval = [-pair["interval"][1], -pair["interval"][0]]
    return {
        "form": form,
        "combined_area": areas[form],
        "against": against,
        "against_area": areas[against],
        "paired_difference": difference,
        "interval": interval,
        "difference_basis": f"{form} minus {against}",
        "rule": "the higher paired detection-curve area on the combined verdict",
        "tie": pair["interval"][0] <= 0.0 <= pair["interval"][1],
    }


def measure_sample(packet: dict[str, Any], labels: dict[str, Any]) -> dict[str, Any]:
    """Score both forms on the sample, per verdict and on the combined verdict."""
    from iter_codex.standard_names.reader_measurement import (
        ArmScores,
        LabelSet,
        Population,
        QuestionForm,
        measure,
    )

    model_scores, model_spend = read_model(packet)
    stage_scores, stage_spend = read_current_stage(packet)
    population = Population(
        names=tuple(item["family"] for item in packet["items"]),
        seeds=tuple(item["seed"] for item in packet["items"]),
    )
    label_items = {item["item"]: item for item in labels["items"]}
    verdicts = ["quantity", "spelling", "template", "combined"]

    def labels_for(verdict: str) -> tuple[int, ...]:
        out: list[int] = []
        for item in packet["items"]:
            row = label_items[item["item"]]
            if verdict == "combined":
                out.append(
                    0 if row["quantity"] and row["spelling"] and row["template"] else 1
                )
            else:
                out.append(0 if row[verdict] else 1)
        return tuple(out)

    # The harness's negative control: a label set whose provenance names an arm
    # under test. It is refused, which is the contract; it is not a reference.
    control = LabelSet(
        labels=tuple(1 for _ in packet["items"]),
        provenance="planted label set produced by the decision-reader arm",
    )
    results: dict[str, Any] = {}
    for verdict in verdicts:
        arms = (
            ArmScores(
                name="current-stage",
                probabilities=_by_verdict(stage_scores, verdict),
                spend_usd=stage_spend,
                served_models=(MODEL_SEAT,),
            ),
            ArmScores(
                name="decision-reader",
                probabilities=_by_verdict(model_scores, verdict),
                spend_usd=model_spend,
                served_models=(MODEL_SEAT,),
            ),
        )
        results[verdict] = measure(
            population=population,
            question=QuestionForm(
                kind="family-verdict",
                text=(
                    "Does every member measure the family's one quantity, do the "
                    "members share one spelling pattern, and do the members share "
                    "one description template?"
                ),
            ),
            labels=LabelSet(labels=labels_for(verdict), provenance=LABEL_PROVENANCE),
            arms=arms,
            negative_control=control,
        )

    adopted = adopt(results)
    record = {
        "schema": "imas-codex.family-verdicts/1/measurement",
        "measured_at": datetime.now(UTC).isoformat(),
        "packet_digest": packet["digest"],
        "label_provenance": LABEL_PROVENANCE,
        "sample_size": packet["sample_size"],
        "strata": list(SEEDS),
        "reads_per_family": READS,
        "model_seat": MODEL_SEAT,
        "label_counts": {
            verdict: {
                "inconsistent": sum(labels_for(verdict)),
                "consistent": len(packet["items"]) - sum(labels_for(verdict)),
            }
            for verdict in verdicts
        },
        "answers": results,
        "adopted": adopted,
    }
    RECORD.write_text(json.dumps(record, indent=1) + "\n")
    print(
        f"measured {packet['sample_size']} families; adopted "
        f"{adopted['form']} (area {adopted['combined_area']:.3f} against "
        f"{adopted['against']} {adopted['against_area']:.3f}; difference "
        f"{adopted['paired_difference']:+.3f}, interval "
        f"[{adopted['interval'][0]:+.3f}, {adopted['interval'][1]:+.3f}])"
    )
    return record


# ---------------------------------------------------------------------------
# Reading every family with the adopted form
# ---------------------------------------------------------------------------


def read_all(gc: Any) -> dict[str, Any]:
    """Read every live family with the adopted form and write the record."""
    from concurrent.futures import ThreadPoolExecutor

    from iter_codex.standard_names.family_consistency import (
        FAMILY_VERDICTS,
        read_family_verdicts,
    )

    parents = [row["parent"] for row in live_parents(gc)]
    families = read_families(gc, parents)

    def read_one(parent: str) -> tuple[dict[str, Any], float]:
        family = families[parent]
        answer, calls, cost = read_family_verdicts(family, reads=READS)
        verdicts = answer.as_record()
        inconsistent = [
            verdict
            for verdict, _ in FAMILY_VERDICTS
            if not getattr(answer, verdict).consistent
        ]
        return {
            "family": parent,
            "members": [member.id for member in family.members],
            "inconsistent": bool(inconsistent),
            "inconsistent_verdicts": inconsistent,
            "outlying_members": sorted(
                {
                    member
                    for verdict in inconsistent
                    for member in verdicts[verdict]["outlying_members"]
                }
            ),
            "verdicts": verdicts,
            "calls": calls,
        }, cost

    done: dict[str, tuple[dict[str, Any], float]] = {}
    if READ_CHECKPOINT.exists():
        for line in READ_CHECKPOINT.read_text().splitlines():
            if not line.strip():
                continue
            entry = json.loads(line)
            done[entry["item"]["family"]] = (entry["item"], entry["cost"])
        print(f"resuming with {len(done)} families already read")

    pending = [parent for parent in sorted(families) if parent not in done]
    READ_CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    from concurrent.futures import as_completed

    with (
        READ_CHECKPOINT.open("a") as checkpoint,
        ThreadPoolExecutor(max_workers=WORKERS) as pool,
    ):
        futures = {pool.submit(read_one, parent): parent for parent in pending}
        for future in as_completed(futures):
            item, cost = future.result()
            done[item["family"]] = (item, cost)
            checkpoint.write(
                json.dumps(
                    {
                        "item": item,
                        "cost": cost,
                        "written_at": datetime.now(UTC).isoformat(),
                    }
                )
                + "\n"
            )
            checkpoint.flush()

    items = [done[parent][0] for parent in sorted(done)]
    spend = sum(done[parent][1] for parent in done)
    summary = {
        "read_at": datetime.now(UTC).isoformat(),
        "model_seat": MODEL_SEAT,
        "reads_per_family": READS,
        "population": {
            "live_parents": len(items),
            "multi_member": sum(1 for item in items if len(item["members"]) > 1),
            "single_member": sum(1 for item in items if len(item["members"]) == 1),
        },
        "inconsistent_families": sum(1 for item in items if item["inconsistent"]),
        "inconsistent_by_verdict": {
            verdict: sum(
                1 for item in items if verdict in item["inconsistent_verdicts"]
            )
            for verdict, _ in FAMILY_VERDICTS
        },
        "spend_usd": spend,
        "items": items,
    }
    RAW_READ.parent.mkdir(parents=True, exist_ok=True)
    RAW_READ.write_text(json.dumps(summary, indent=1) + "\n")
    print(
        f"read {len(items)} families, {summary['inconsistent_families']} inconsistent, "
        f"spend ${spend:.4f}; raw at {RAW_READ}"
    )
    return summary


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=("packet", "labels", "measure", "read-all", "controls", "verify"),
    )
    args = parser.parse_args(argv)
    if args.command == "verify":
        problems = verify()
        for problem in problems:
            print(f"PROBLEM: {problem}")
        print("verify: ok" if not problems else f"verify: {len(problems)} problem(s)")
        return 0 if not problems else 1

    from iter_codex.graph.client import GraphClient

    gc = GraphClient()
    if args.command == "packet":
        draw_packet(gc)
    elif args.command == "labels":
        write_label_template()
    elif args.command == "measure":
        packet = load_packet()
        measure_sample(packet, load_labels(packet))
    elif args.command == "read-all":
        read_all(gc)
    elif args.command == "controls":
        run_controls(gc)
    return 0


def verify() -> list[str]:
    """Re-check the committed record without the graph or the model."""
    problems: list[str] = []
    if not PACKET.exists():
        return ["the packet is absent"]
    packet = json.loads(PACKET.read_text())
    if digest(packet["items"]) != packet["digest"]:
        problems.append("the packet's items no longer match its digest")
    if len(packet["items"]) < 60:
        problems.append(
            f"the sample holds {len(packet['items'])} families, fewer than 60"
        )
    seen = Counter(item["seed"] for item in packet["items"])
    if set(seen) != set(SEEDS):
        problems.append(f"the sample does not hold every stratum: {sorted(seen)}")
    if not LABELS.exists() or not RECORD.exists():
        return problems + ["the labels or the measurement record are absent"]
    labels = json.loads(LABELS.read_text())
    if labels.get("packet_digest") != packet["digest"]:
        problems.append("the labels were read against another packet")
    unread = [
        row["item"]
        for row in labels["items"]
        if any(row[verdict] is None for verdict in ("quantity", "spelling", "template"))
    ]
    if unread:
        problems.append(f"{len(unread)} labelled families are incomplete: {unread[:5]}")
    record = json.loads(RECORD.read_text())
    if record.get("packet_digest") != packet["digest"]:
        problems.append("the record was measured on another packet")
    for verdict in ("quantity", "spelling", "template", "combined"):
        answered = record["answers"].get(verdict)
        if answered is None:
            problems.append(f"the {verdict} verdict was never measured")
    if not CONTROLS.exists():
        problems.append("the planted-family controls are absent")
        return problems
    controls = json.loads(CONTROLS.read_text())
    for verdict in ("quantity", "spelling", "template"):
        control = controls["controls"].get(verdict)
        if control is None:
            problems.append(f"no planted family for the {verdict} verdict")
        elif control.get("flagged") is not True:
            problems.append(
                f"the {verdict} control was not flagged on its own verdict by "
                f"the adopted form"
            )
    return problems


def planted_controls(base: Any, make_member: Any, Family: Any) -> dict[str, Any]:
    """One planted family per verdict, each carrying one injected defect.

    Every plant reuses a live family's names and definitions and changes exactly
    one member, so a flag on the plant's own verdict is evidence about the one
    change rather than about how the family was built. The injected content is
    fixed here rather than drawn from a second family so the control says what
    defect it planted without a second reader in the loop.
    """
    members = list(base.members)
    if len(members) < 3:
        raise ValueError(
            "a planted family needs at least three members so one changed "
            f"member is a minority; the base family has {len(members)}"
        )
    target = members[-1]
    parent = base.parent

    def with_member(changed: Any) -> Any:
        return Family(
            parent=parent,
            members=tuple(
                changed if member.id == target.id else member for member in members
            ),
        )

    quantity_member = make_member(
        id=target.id,
        description=(
            "The energy confinement time of a plasma is the stored thermal "
            "energy divided by the total heating power."
        ),
        documentation=target.documentation,
        unit=target.unit,
    )

    suffix = f"_{parent}"
    if target.id.endswith(suffix):
        qualifier = target.id[: -len(suffix)]
        respelled = f"{parent}_{qualifier}"
    else:
        respelled = f"{target.id}{suffix}"
    spelling_member = make_member(
        id=respelled,
        description=target.description,
        documentation=target.documentation,
        unit=target.unit,
    )

    template_member = make_member(
        id=target.id,
        description=(
            "For the family member described here, the quantity stated is: "
            f"{target.description}"
        ),
        documentation=target.documentation,
        unit=target.unit,
    )

    return {
        "quantity": with_member(quantity_member),
        "spelling": with_member(spelling_member),
        "template": with_member(template_member),
    }


def run_controls(gc: Any) -> dict[str, Any]:
    """Plant one family per verdict and read each with the adopted form."""
    from iter_codex.standard_names.family_consistency import (
        Family,
        FamilyMember,
        read_family_verdicts,
    )

    record = json.loads(RECORD.read_text())
    adopted = record["adopted"]["form"]
    if adopted != "decision-reader":
        raise SystemExit(
            "the rule form was adopted and has no template detector, so the "
            "planted-family controls cannot all be run as the plan asks; "
            "report this rather than weakening the control"
        )
    packet = load_packet()
    # Plant into a family the blind labels call consistent on all three verdicts,
    # so the flag the control measures is caused by the one injected defect and
    # every control starts from the same clean base. Among those, the largest
    # gives the injected member the clearest minority.
    labels = load_labels(packet)
    consistent_ids = {
        row["item"]
        for row in labels["items"]
        if row["quantity"] and row["spelling"] and row["template"]
    }
    all_true = [item for item in packet["items"] if item["item"] in consistent_ids]
    if not all_true:
        raise SystemExit(
            "no blind-labelled family is consistent on all three verdicts, so a "
            "planted defect cannot be separated from a family already "
            "inconsistent; report this rather than planting into a dirty base"
        )
    base_item = max(all_true, key=lambda item: len(item["members"]))
    if len(base_item["members"]) < 3:
        raise SystemExit(
            "no fully consistent labelled family has three members; a planted "
            "defect would not be a minority"
        )
    base = family_from_item(base_item)

    def member(**fields: Any) -> FamilyMember:
        return FamilyMember(**fields)

    plants = planted_controls(base, member, Family)
    results: dict[str, Any] = {}
    spend = 0.0
    for verdict, family in plants.items():
        answer, calls, cost = read_family_verdicts(family, reads=READS)
        spend += cost
        own = getattr(answer, verdict)
        results[verdict] = {
            "family": family.parent,
            "flagged": (not own.consistent),
            "outlying_members": list(own.outlying_members),
            "reason": own.reason,
            "all_verdicts": answer.as_record(),
            "calls": calls,
        }
    payload = {
        "schema": "imas-codex.family-verdicts/1/controls",
        "adopted_form": adopted,
        "base_family": base.parent,
        "spend_usd": spend,
        "controls": results,
    }
    CONTROLS.write_text(json.dumps(payload, indent=1) + "\n")
    # The negative-control log: one line per control, and a non-zero exit shown
    # by the caller when a control is not flagged.
    lines = ["# planted-family negative controls, adopted form: " + adopted]
    for verdict in ("quantity", "spelling", "template"):
        flagged = results[verdict]["flagged"]
        lines.append(
            f"{verdict}: {'FLAGGED' if flagged else 'NOT-FLAGGED'} "
            f"outliers={results[verdict]['outlying_members']}"
        )
    NEGATIVE_LOG.write_text("\n".join(lines) + "\n")
    missed = [verdict for verdict in results if not results[verdict]["flagged"]]
    print(NEGATIVE_LOG.read_text())
    if missed:
        print(f"NEGATIVE CONTROL FAILED on: {', '.join(missed)}", file=sys.stderr)
        raise SystemExit(1)
    return payload


if __name__ == "__main__":
    sys.exit(main())
