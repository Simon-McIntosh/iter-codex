"""Run the family consistency pass over every family the equilibrium group touches.

The pass runs a rule pre-filter and then a model reader. The rules compare each
family's normalised forms and raise only the differences they can name exactly.
The model reader is shown every member of a family together — name, definition,
documentation, unit and source text — and reports only the closed set of
inconsistency classes fixed in advance, every flag naming the members, the field
and the differing words. This script makes that pass observable. It walks the
live graph read-only, records what each family showed and what came back,
proposes one in-memory repair per flagged member touching only the flagged
field, and re-runs the rule pass over the repaired record to show the repair
closes the flag. The model's own flags are checked before they are accepted and
the cost it reports is added up beside the section's ceiling.

Nothing stored changes. The script captures the stored state of every name it
reads before and after the pass, and it arms counters on the two boundaries a
write or a model call would cross, so a pass that reached either would record it
rather than print a zero that cannot be wrong.

Three controls run in the same pass: a family already consistent must come back
unchanged, a family whose members differ only in wording must not be judged
inconsistent, and a family with one member defining an operator over a different
operand must be flagged on that member and on no other. ``--check`` re-verifies
the committed JSON without the graph and exits non-zero if any control has
stopped holding.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import random
import subprocess
import time
from collections import Counter
from datetime import UTC, datetime
from html import escape
from pathlib import Path
from typing import Any

from iter_codex.standard_names import family_consistency as fc

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[3]
DATA = ROOT / "family-consistency.json"
PAGE = ROOT / "family-consistency.html"
PACKET = ROOT / "family-consistency-packet.json"
KEY = ROOT / "family-consistency-adjudication-key.json"
#: The second sample, whose seed is recorded here and in its own packet.
SAMPLE_SEEDS = (9, 23)
PACKET_SECOND = ROOT / "family-consistency-packet-seed23.json"
KEY_SECOND = ROOT / "family-consistency-adjudication-key-seed23.json"
ADJUDICATION = (
    ROOT.parent / "sn-audited-group-release" / "equilibrium-adjudication.json"
)
NEGATIVE_LOG = (
    Path.home() / ".cache" / "iter-codex-family-consistency" / "negative-control.log"
)
SCHEMA = "imas-codex.standard-name-family-consistency/1"
NODE = "family-consistency"
SAMPLE_SIZE = 20
GATE_REVISION = "cff24fc61e045fa3e0a6fa544b5da5775b567c56"
GATE_LINES = (
    ("the focused test file", "51 passed, 1 warning in 5.35s", "EXIT=0"),
    (
        "the mutated-detector control",
        "9 failed, 42 passed, 1 warning in 6.63s",
        "EXIT=1",
    ),
)
SPEND_CEILING_USD = 10.0


def git(*args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO), "--no-optional-locks", *args], text=True
    ).strip()


def digest(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


def equilibrium_members() -> list[str]:
    payload = json.loads(ADJUDICATION.read_text())
    return [str(member) for member in payload["members"]]


_STORED_QUERY = """
MATCH (sn:StandardName)
WHERE sn.id IN $ids
RETURN sn.id AS id, sn.description AS description,
       sn.documentation AS documentation, sn.unit AS unit,
       sn.name_stage AS name_stage
"""


def stored_state(gc: Any, ids: list[str]) -> dict[str, Any]:
    rows = sorted(
        (dict(row) for row in gc.query(_STORED_QUERY, ids=ids)),
        key=lambda row: row.get("id") or "",
    )
    plain = json.loads(json.dumps(rows, default=str, sort_keys=True))
    return {"rows": len(rows), "digest": digest(plain)}


@contextlib.contextmanager
def measured_spend():
    """Count the model calls and graph writes the pass actually makes.

    A hardcoded zero cannot be wrong, so it cannot be evidence. Both counters
    sit on the boundary a call would cross, and the set of armed boundaries
    travels in the report so an instrumentation that failed to install is
    visible rather than silently reporting zero.
    """
    counts: dict[str, Any] = {"model_calls": 0, "graph_writes": 0, "armed": []}
    restores: list[tuple[Any, str, Any]] = []

    try:
        from iter_codex.discovery.base import llm as base_llm

        original_call = getattr(base_llm, "call_llm_structured", None)
        if original_call:

            def counted_call(*args, _original=original_call, **kwargs):
                counts["model_calls"] += 1
                return _original(*args, **kwargs)

            base_llm.call_llm_structured = counted_call
            restores.append((base_llm, "call_llm_structured", original_call))

        original_acall = getattr(base_llm, "acall_llm_structured", None)
        if original_acall:

            async def counted_acall(*args, _original=original_acall, **kwargs):
                counts["model_calls"] += 1
                return await _original(*args, **kwargs)

            base_llm.acall_llm_structured = counted_acall
            restores.append((base_llm, "acall_llm_structured", original_acall))

        if original_call or original_acall:
            counts["armed"].append("model")
    except ImportError:
        pass

    try:
        from iter_codex.graph.client import GraphClient
        from iter_codex.standard_names.case_file import assert_read_only

        original_query = GraphClient.query

        def counted_query(self, cypher, *args, **kwargs):
            try:
                assert_read_only([str(cypher)])
            except ValueError:
                counts["graph_writes"] += 1
            return original_query(self, cypher, *args, **kwargs)

        GraphClient.query = counted_query
        restores.append((GraphClient, "query", original_query))
        counts["armed"].append("graph")
    except ImportError:
        pass

    try:
        yield counts
    finally:
        for owner, name, original in reversed(restores):
            setattr(owner, name, original)


def _member(name: str, **kwargs: Any) -> fc.FamilyMember:
    return fc.FamilyMember(id=name, **kwargs)


def operator_members(result: fc.FamilyResult) -> list[str]:
    return sorted(
        {
            name
            for flag in result.flags
            if flag.cls == "operator"
            for name in flag.members
        }
    )


def planted_controls() -> dict[str, Any]:
    consistent = fc.Family(
        parent="magnetic_field_magnitude",
        members=(
            _member(
                "toroidal_magnetic_field_magnitude",
                description=(
                    "Toroidal magnitude is the strength of the toroidal component "
                    "of the local magnetic induction."
                ),
                unit="T",
            ),
            _member(
                "poloidal_magnetic_field_magnitude",
                description=(
                    "Poloidal magnitude is the strength of the poloidal component "
                    "of the local magnetic induction."
                ),
                unit="T",
            ),
        ),
    )
    wording = fc.Family(
        parent="magnetic_field_magnitude",
        members=(
            _member(
                "toroidal_magnetic_field_magnitude",
                documentation=(
                    "Toroidal magnitude is the strength of the toroidal component "
                    "of the local magnetic induction vector."
                ),
                unit="T",
            ),
            _member(
                "poloidal_magnetic_field_magnitude",
                documentation=(
                    "Poloidal magnitude is the size of that component of the "
                    "local magnetic induction which lies in the poloidal plane."
                ),
                unit="T",
            ),
        ),
    )
    operator = fc.Family(
        parent="quantity",
        members=(
            _member(
                "flux_surface_averaged_quantity_at_pedestal_top",
                description=(
                    "Quantity averaged over a flux surface gives the mean at the "
                    "pedestal top."
                ),
                unit="m",
            ),
            _member(
                "flux_surface_averaged_quantity_at_magnetic_axis",
                description=(
                    "Quantity averaged over a flux surface gives the mean at the "
                    "magnetic axis."
                ),
                unit="m",
            ),
            _member(
                "flux_surface_averaged_quantity_at_x_point",
                description=(
                    "Quantity averaged over the plasma volume gives the mean at "
                    "the x-point."
                ),
                unit="m",
            ),
        ),
    )

    unchanged = fc.run_family(consistent)
    wording_flags, _ = fc.check_family(wording)
    planted = fc.run_family(operator)
    flagged = operator_members(planted)

    negative = (
        f"planted operator family {operator.parent}: "
        f"members {[entry.id for entry in operator.members]}; "
        f"operator flags on {flagged}; expected "
        f"['flux_surface_averaged_quantity_at_x_point']; "
        f"outcome {planted.as_record()['outcome']}; "
        f"repairs {[f'{repair.member}:{repair.field}' for repair in planted.repairs]}"
    )
    NEGATIVE_LOG.parent.mkdir(parents=True, exist_ok=True)
    NEGATIVE_LOG.write_text(negative + "\n")

    controls: dict[str, Any] = {
        "consistent_family": {
            "family": consistent.parent,
            "members": [entry.id for entry in consistent.members],
            "flags": len(unchanged.flags),
            "outcome": unchanged.as_record()["outcome"],
            "held": not unchanged.flags,
        },
        "wording_only": {
            "family": wording.parent,
            "members": [entry.id for entry in wording.members],
            "flags": len(wording_flags),
            "held": wording_flags == [],
        },
        "planted_operator": {
            "family": operator.parent,
            "members": [entry.id for entry in operator.members],
            "flagged_members": flagged,
            "expected_members": ["flux_surface_averaged_quantity_at_x_point"],
            "repair_count": len(planted.repairs),
            "log": str(NEGATIVE_LOG),
            "held": flagged == ["flux_surface_averaged_quantity_at_x_point"],
        },
    }
    controls["all_held"] = all(
        controls[name]["held"]
        for name in ("consistent_family", "wording_only", "planted_operator")
    )
    controls["negative_control_fired"] = controls["planted_operator"]["held"]
    controls["positive_control_held"] = controls["consistent_family"]["held"]
    return controls


def family_record(
    family: fc.Family, result: fc.FamilyResult, *, render: bool = False
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "parent": family.parent,
        "domain": family.domain,
        "members_read": [entry.id for entry in family.members],
        "members_outside_group": [
            entry.id for entry in family.members if not entry.in_group
        ],
        "fields_read": ["name", "definition", "documentation", "unit", "source text"],
        "flags": [
            {
                "class": flag.cls,
                "field": flag.field,
                "members": list(flag.members),
                "differing": [list(item) for item in flag.differing],
                "expected": flag.expected,
            }
            for flag in result.flags
        ],
        "repairs": [
            {
                "member": repair.member,
                "field": repair.field,
                "class": repair.cls,
                "before": repair.before,
                "after": repair.after,
            }
            for repair in result.repairs
        ],
        "unresolved": [
            {
                "class": item.cls,
                "members": list(item.members),
                "reason": item.reason,
                "detail": item.detail,
            }
            for item in result.unresolved
        ],
        "outcome": result.as_record()["outcome"],
        "consistent_before": result.consistent_before,
        "consistent_after": not result.after_flags and not result.after_unresolved,
        "by_reader": result.as_record()["by_reader"],
        "model_calls": result.model_calls,
        "model_rejected": result.model_rejected,
        "usd": round(result.usd, 6),
    }
    if render:
        after = fc.apply_repairs(family, result.repairs)
        record["before_text"] = fc.render_family(family)
        record["after_text"] = fc.render_family(after)
    return record


def build(*, limit: int = 0) -> dict[str, Any]:
    from iter_codex.graph.client import GraphClient

    started = time.time()
    ids = equilibrium_members()
    usd = 0.0
    with measured_spend() as spend:
        with GraphClient() as gc:
            before = stored_state(gc, ids)
            rows = fc.group_families(ids, gc)
            read = fc.families_from_rows(rows, gc, group_members=ids)
            families: list[dict[str, Any]] = []
            failures: list[dict[str, str]] = []
            for index, family in enumerate(read, 1):
                if limit and index > limit:
                    break
                try:
                    result = fc.read_family_with_model(family)
                except Exception as exc:  # noqa: BLE001 - reported, not swallowed
                    failures.append(
                        {"family": family.parent, "error": type(exc).__name__}
                    )
                    continue
                families.append(family_record(family, result, render=True))
                usd += result.usd
                if index % 20 == 0:
                    print(
                        f"{index}/{len(read)} families in {time.time() - started:.0f}s",
                        flush=True,
                    )
            after = stored_state(gc, ids)

    controls = planted_controls()
    counts = Counter(item["class"] for family in families for item in family["flags"])
    record: dict[str, Any] = {
        "schema": SCHEMA,
        "node": NODE,
        "generated_at": datetime.now(tz=UTC).isoformat(),
        "head": git("rev-parse", "HEAD"),
        "group": "equilibrium",
        "group_member_count": len(ids),
        "family_count": len(families),
        "multi_member_families": sum(
            1 for family in families if len(family["members_read"]) > 1
        ),
        "families": families,
        "flags_by_class": dict(sorted(counts.items())),
        "flag_count": sum(counts.values()),
        "families_flagged": sum(1 for family in families if family["flags"]),
        "repair_count": sum(len(family["repairs"]) for family in families),
        "families_repaired": sum(1 for family in families if family["repairs"]),
        "unresolved_count": sum(len(family["unresolved"]) for family in families),
        "families_unresolved": sum(1 for family in families if family["unresolved"]),
        "controls": controls,
        "by_reader": {
            "rules": sum(family["by_reader"]["rules"] for family in families),
            "model": sum(family["by_reader"]["model"] for family in families),
        },
        "model_rejected": sum(len(family["model_rejected"]) for family in families),
        "gate": {
            "revision": GATE_REVISION,
            "lines": [list(line) for line in GATE_LINES],
        },
        "spend": {
            "model_calls": spend["model_calls"],
            "reads_per_family": fc.MODEL_READS,
            "graph_writes": spend["graph_writes"],
            "armed": spend["armed"],
            "usd": round(usd, 6),
            "ceiling_usd": SPEND_CEILING_USD,
        },
        "stored_before": before,
        "stored_after": after,
        "stored_unchanged": before == after,
        "elapsed_seconds": round(time.time() - started, 1),
        "failures": failures,
    }
    record["families_digest"] = digest(record["families"])
    return record


def adjudication_packet(
    record: dict[str, Any], seed: int
) -> tuple[dict[str, Any], dict[str, Any]]:
    """A seeded sample of families, rendered before and after, with a sealed key.

    The packet carries no class label and no expected member: the adjudicator
    reads the two renders and decides, member by member, whether each is sound.
    The key records what the pass claimed, so the coordinator can compare the
    two after adjudicating rather than before.
    """
    candidates = [
        family for family in record["families"] if len(family["members_read"]) > 1
    ] or list(record["families"])
    rng = random.Random(seed)
    sample = rng.sample(candidates, min(SAMPLE_SIZE, len(candidates)))
    sample.sort(key=lambda family: family["parent"])
    items = [
        {
            "item": index,
            "family": family["parent"],
            "members": family["members_read"],
            "before": family["before_text"],
            "after": family["after_text"],
            "question": (
                "For each member, say whether its name, definition, "
                "documentation and unit are sound in the before render and in "
                "the after render."
            ),
        }
        for index, family in enumerate(sample, 1)
    ]
    key = {
        "seed": seed,
        "sample_size": len(sample),
        "items": {
            str(index): {
                "family": family["parent"],
                "claimed_flags": family["flags"],
                "claimed_repairs": family["repairs"],
                "claimed_unresolved": family["unresolved"],
                "consistent_before": family["consistent_before"],
                "consistent_after": family["consistent_after"],
                "outcome": family["outcome"],
            }
            for index, family in enumerate(sample, 1)
        },
    }
    return (
        {
            "schema": f"{SCHEMA}/blind-packet",
            "seed": seed,
            "candidates": len(candidates),
            "items": items,
        },
        {"schema": f"{SCHEMA}/adjudication-key", "key": key},
    )


def _table(headers: list[str], rows: list[list[str]]) -> str:
    head = "".join(f"<th>{escape(header)}</th>" for header in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{escape(cell)}</td>" for cell in row) + "</tr>"
        for row in rows
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def render(record: dict[str, Any]) -> str:
    controls = record["controls"]
    class_rows = [
        [name, str(count), fc.CLASS_BY_ID[name]]
        for name, count in record["flags_by_class"].items()
    ]
    family_rows = [
        [
            family["parent"],
            str(len(family["members_read"])),
            ", ".join(sorted({item["class"] for item in family["flags"]})) or "none",
            str(len(family["repairs"])),
            ", ".join(
                f"{item['class']}:{item['reason']}" for item in family["unresolved"]
            )
            or "none",
            str(len(family["model_rejected"])),
            family["outcome"],
        ]
        for family in record["families"]
    ]
    repeated = [
        family
        for family in record["families"]
        if family["flags"] or family["unresolved"] or family["model_rejected"]
    ]
    detail = "".join(
        f"<h3>{escape(family['parent'])}</h3>"
        f"<p>members read: {escape(', '.join(family['members_read']))}</p>"
        + "".join(
            f"<p><strong>{escape(flag['class'])} · "
            f"{escape(flag['field'])}</strong>: "
            + "; ".join(
                f"<code>{escape(member)}</code> writes "
                f"&ldquo;{escape(written)}&rdquo;, the family writes "
                f"&ldquo;{escape(agreed)}&rdquo;"
                for member, written, agreed in flag["differing"]
            )
            + "</p>"
            for flag in family["flags"]
        )
        + "".join(
            f"<p>proposed repair, <code>{escape(repair['member'])}</code> · "
            f"{escape(repair['field'])}: "
            f"&ldquo;{escape(repair['before'])}&rdquo; &rarr; "
            f"&ldquo;{escape(repair['after'])}&rdquo;</p>"
            for repair in family["repairs"]
        )
        + "".join(
            f"<p>read but refused ({escape(item['class'])} · "
            f"{escape(item['field'])} · {escape(item['reason'])}): "
            + "; ".join(
                f"<code>{escape(member)}</code> writes "
                f"&ldquo;{escape(written)}&rdquo;, the family writes "
                f"&ldquo;{escape(agreed)}&rdquo;"
                for member, written, agreed in item["differing"]
            )
            + "</p>"
            for item in family["model_rejected"]
        )
        + f"<pre>{escape(family['before_text'])}</pre>"
        for family in repeated
    )
    spend = record["spend"]
    gate = record["gate"]
    gate_sentence = "; ".join(
        f"{label} ran <code>{escape(summary)}</code> ({outcome})"
        for label, summary, outcome in gate["lines"]
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Family consistency pass</title>
<style>
body {{ font-family: system-ui, sans-serif; max-width: 70rem; margin: 2rem auto; line-height: 1.45; }}
table {{ border-collapse: collapse; margin: 1rem 0; }}
th, td {{ border-bottom: 1px solid #ccc; padding: 0.25rem 0.6rem; text-align: left; vertical-align: top; }}
pre {{ background: #f6f6f6; padding: 0.75rem; overflow-x: auto; white-space: pre-wrap; }}
code {{ background: #f6f6f6; padding: 0 0.2rem; }}
</style>
</head>
<body>
<h1>Family consistency pass</h1>
<p>Two readers see every family. A rule pre-filter compares each family's
normalised forms and raises only the differences it can name exactly. The model
reader is then shown every member together — name, definition, documentation,
unit and source text — and returns either the family unchanged or a flagged
inconsistency naming the members, the field and the differing words. The
classes are fixed in advance; a difference of wording alone is not one. Every
model flag is checked before it is accepted: an unknown class or field, a
member outside the family, words that are not in the quoted field, a
difference of wording alone, an agreed form no other member writes, a phrase
lifted out of another member's sentence slot, a whole sentence replaced by a
phrase, or a repair that would leave the member denying it in another field is
refused and counted, and each refusal is shown under its family. Nothing stored is changed:
each repair is a proposed record written here, touching only the flagged field
of the flagged member.</p>
<p>Head <code>{escape(record["head"])}</code>; generated {
        escape(record["generated_at"])
    };
group <code>{escape(record["group"])}</code>.</p>
<h2>Result</h2>
{
        _table(
            ["measure", "count"],
            [
                ["names in the group", str(record["group_member_count"])],
                ["families read", str(record["family_count"])],
                [
                    "families with more than one member",
                    str(record["multi_member_families"]),
                ],
                ["families flagged", str(record["families_flagged"])],
                ["flags", str(record["flag_count"])],
                ["flags from the rule pre-filter", str(record["by_reader"]["rules"])],
                ["flags from the model reader", str(record["by_reader"]["model"])],
                [
                    "model flags refused as unreadable",
                    str(record["model_rejected"]),
                ],
                ["families with a proposed repair", str(record["families_repaired"])],
                ["proposed repairs", str(record["repair_count"])],
                [
                    "families with an unresolved inconsistency",
                    str(record["families_unresolved"]),
                ],
            ],
        )
    }
<figure id="family-consistency-family-sizes">
<img src="/imas-codex/figures/sn-case-file-generation/family-consistency/family-sizes.svg"
  alt="Families per member-count band, split into families with no accepted flag and families flagged">
<figcaption>Families of the equilibrium group by member count, split by whether
the pass left the family with no accepted flag or flagged it. Drawn by
<code>docs/figures/sn-case-file-generation/family-consistency/make_family_sizes.py</code>
from the family record in this fragment's JSON.</figcaption>
</figure>
<h2>Flags by class</h2>
{_table(["class", "count", "what it is"], class_rows) if class_rows else "<p>None.</p>"}
<h2>Controls</h2>
{
        _table(
            ["control", "held", "detail"],
            [
                [
                    "a consistent family comes back unchanged",
                    str(controls["consistent_family"]["held"]),
                    f"{controls['consistent_family']['family']}: {controls['consistent_family']['flags']} flag(s), outcome {controls['consistent_family']['outcome']}",
                ],
                [
                    "wording alone is not a class",
                    str(controls["wording_only"]["held"]),
                    f"{controls['wording_only']['family']}: {controls['wording_only']['flags']} flag(s)",
                ],
                [
                    "a planted operator difference is flagged on that member",
                    str(controls["planted_operator"]["held"]),
                    f"flagged {', '.join(controls['planted_operator']['flagged_members'])}; log {controls['planted_operator']['log']}",
                ],
            ],
        )
    }
<p>All controls held: <strong>{controls["all_held"]}</strong>.</p>
<h2>Gate</h2>
<p>Both gate logs were captured at revision
<code>{escape(gate["revision"])}</code>: {gate_sentence}.</p>
<h2>Spend and stored state</h2>
<p>Model calls: {spend["model_calls"]} (counters armed on: {
        escape(", ".join(spend["armed"]))
    }).
Graph writes: {spend["graph_writes"]}. Spend USD {spend["usd"]:.2f} against a
ceiling of USD {spend["ceiling_usd"]:.2f}.</p>
<p>Stored state of the {record["stored_before"]["rows"]} names read: digest before
<code>{escape(record["stored_before"]["digest"][:16])}</code>, after
<code>{escape(record["stored_after"]["digest"][:16])}</code>; unchanged
<strong>{record["stored_unchanged"]}</strong>.</p>
<h2>Per family</h2>
{
        _table(
            [
                "family",
                "members",
                "flags",
                "repairs",
                "unresolved",
                "refused",
                "outcome",
            ],
            family_rows,
        )
    }
<h2>Blind adjudication</h2>
<p>Two seeded {SAMPLE_SIZE}-family samples are written as before and after
renders with no class label and no count of how many families in the sample
were flagged: seeds {SAMPLE_SEEDS[0]} and {SAMPLE_SEEDS[1]}, in
<code>{escape(PACKET.name)}</code> and <code>{escape(PACKET_SECOND.name)}</code>.
The pass's own claims are sealed in <code>{escape(KEY.name)}</code> and
<code>{escape(KEY_SECOND.name)}</code>, so the coordinator can adjudicate each
sample blind and compare afterwards. Adjudication is the coordinating session's
work and is recorded there, not here.</p>
<h2>Families carrying a flag, an unresolved inconsistency, or a refused finding</h2>
{detail or "<p>None.</p>"}
</body>
</html>
"""


def verify(record: dict[str, Any]) -> list[str]:
    problems: list[str] = []
    if record.get("schema") != SCHEMA:
        problems.append("schema does not match")
    controls = record.get("controls") or {}
    if not controls.get("all_held"):
        problems.append("a planted control no longer holds")
    if not controls.get("negative_control_fired"):
        problems.append("the negative control did not fire")
    if not record.get("stored_unchanged"):
        problems.append("stored state changed during the pass")
    spend = record.get("spend") or {}
    if spend.get("model_calls") + len(record.get("failures") or []) < record.get(
        "multi_member_families", 0
    ):
        problems.append("fewer model calls than families with members to compare")
    if spend.get("graph_writes") != 0:
        problems.append("the pass wrote to the graph")
    if not record.get("families"):
        problems.append("no family was recorded")
    if record.get("families_digest") != digest(record.get("families")):
        problems.append("the family record no longer matches its digest")
    for family in record.get("families") or []:
        members = family.get("members_read") or []
        for flag in family.get("flags") or []:
            if flag["class"] not in fc.CLASS_BY_ID:
                problems.append(f"{family['parent']}: unknown class {flag['class']}")
            if not set(flag["members"]) <= set(members):
                problems.append(f"{family['parent']}: flag names a non-member")
            if not flag.get("differing"):
                problems.append(f"{family['parent']}: flag carries no differing words")
        for repair in family.get("repairs") or []:
            if repair["member"] not in members:
                problems.append(f"{family['parent']}: repair names a non-member")
            if repair.get("after") == repair.get("before"):
                problems.append(f"{family['parent']}: a repair changes nothing")
        for item in family.get("unresolved") or []:
            if item["reason"] not in fc.UNRESOLVED_REASONS:
                problems.append(
                    f"{family['parent']}: untyped unresolved reason {item['reason']}"
                )
        if family.get("flags") and not (
            family.get("repairs") or family.get("unresolved")
        ):
            problems.append(
                f"{family['parent']}: a flag has neither a repair nor a reason"
            )
    if not PAGE.exists():
        problems.append("the page is missing")
    elif PAGE.read_text() != render(record):
        problems.append("the committed page is not what the generator renders")
    for seed, packet_path, key_path in (
        (SAMPLE_SEEDS[0], PACKET, KEY),
        (SAMPLE_SEEDS[1], PACKET_SECOND, KEY_SECOND),
    ):
        if not packet_path.exists() or not key_path.exists():
            problems.append(f"the packet for seed {seed} is missing")
            continue
        packet = json.loads(packet_path.read_text())
        if "flagged_in_sample" in packet:
            problems.append(f"the packet for seed {seed} states how many were flagged")
        if packet.get("seed") != seed:
            problems.append(f"the packet for seed {seed} names another seed")
        if len(packet.get("items") or []) != min(
            SAMPLE_SIZE, packet.get("candidates", 0)
        ):
            problems.append(f"the packet for seed {seed} carries another sample size")
    if not record.get("gate") or not record["gate"].get("revision"):
        problems.append("the record does not carry the gate revision")
    spend = record.get("spend") or {}
    if spend.get("usd", 0) > spend.get("ceiling_usd", 0):
        problems.append("the section spent more than its ceiling")
    return problems


def write_artifacts(record: dict[str, Any], *, write_record: bool) -> None:
    """Written from the record alone, so a wording change needs no new read."""
    if write_record:
        DATA.write_text(json.dumps(record, indent=2) + "\n")
    PAGE.write_text(render(record))
    for seed, packet_path, key_path in (
        (SAMPLE_SEEDS[0], PACKET, KEY),
        (SAMPLE_SEEDS[1], PACKET_SECOND, KEY_SECOND),
    ):
        packet, key = adjudication_packet(record, seed)
        packet_path.write_text(json.dumps(packet, indent=2) + "\n")
        key_path.write_text(json.dumps(key, indent=2) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument(
        "--render-only",
        action="store_true",
        help="Re-render the page and packets from the committed record, without "
        "reading the families again.",
    )
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if args.check:
        record = json.loads(DATA.read_text())
        problems = verify(record)
        for problem in problems:
            print(f"FAIL {problem}")
        print("check: OK" if not problems else f"check: {len(problems)} problem(s)")
        return 0 if not problems else 1
    if args.render_only:
        record = json.loads(DATA.read_text())
        write_artifacts(record, write_record=False)
        print("rendered from the committed record")
        return 0
    record = build(limit=args.limit)
    write_artifacts(record, write_record=True)
    print(
        json.dumps(
            {
                "families": record["family_count"],
                "multi_member": record["multi_member_families"],
                "flagged": record["families_flagged"],
                "flags": record["flag_count"],
                "repairs": record["repair_count"],
                "unresolved": record["unresolved_count"],
                "controls_held": record["controls"]["all_held"],
                "stored_unchanged": record["stored_unchanged"],
                "failures": record["failures"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
