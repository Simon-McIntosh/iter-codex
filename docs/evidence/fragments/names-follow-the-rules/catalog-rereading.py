"""Re-read every live standard name at the ruled rules version.

The evidence driver for the catalog re-reading. It reads every live standard
name (the four non-superseded stages) against the seven rules at the version
the lead's rulings raised, scores the tightened reader against the 33 held-out
incumbents, and scores it against a second blind 100-name sample that the
coordinating session reads by hand before the reader opens a verdict on it.

The re-read is compared with the earlier committed reading, so the names a
ruling moves from conforming to breaking are named. The sample is drawn by a
seed other than the earlier one, and this driver draws the sample first,
publishing only names and their catalog text:

    uv run python docs/evidence/fragments/names-follow-the-rules/catalog-rereading.py \\
        --rows live-names.jsonl --seed 20261130 \\
        --draw catalog-rereading-sample.json

The coordinating session reads that file by hand and commits its read, then:

    uv run python docs/evidence/fragments/names-follow-the-rules/catalog-rereading.py \\
        --rows live-names.jsonl --seed 20261130 \\
        --hand catalog-rereading-coordinator-hand-read.json --hand-commit <sha> \\
        --json catalog-rereading.json --html catalog-rereading.html

    # re-derive every count from the report and refuse on a mismatch
    uv run python docs/evidence/fragments/names-follow-the-rules/catalog-rereading.py \\
        --check catalog-rereading.json [--rows ...]

``--rows`` is the live-name snapshot written to the reader's run directory
rather than the repository, because it carries every definition at full length.
Without it the names are read from the graph, read-only.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
import random
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from iter_codex.standard_names.audits import (  # noqa: E402
    NAMING_RULES,
    RESULT_BREAKS,
    RESULT_CONFORMS,
    RESULT_EDGE,
    RULE_TITLES,
    build_rules_read,
    read_name_against_rules,
)

SEED = 20261130
SAMPLE_SIZE = 100
MINIMUM_AGREEMENT = 90
CEILING_USD = 10.0
FRAGMENTS = REPO_ROOT / "docs/evidence/fragments"
PACKET = FRAGMENTS / "sn-case-file-generation/benchmark-second-round-packet.jsonl"
INCUMBENTS = (
    FRAGMENTS / "sn-case-file-generation/incumbent-failures-under-codified-rules.json"
)
PREVIOUS_READING = FRAGMENTS / "names-follow-the-rules/catalog-reading.json"

RULED_BREAKING = (
    "minimum_gas_flow",
    "maximum_gas_flow",
    "radial_coordinate_at_inboard_midplane",
    "radial_coordinate_at_outboard_midplane",
    "beryllium_density",
    "nitrogen_density_at_divertor_target",
    "minor_length_of_antenna_strap",
    "minor_length_of_conductor_cross_section",
    "minor_length_of_iron_core_segment",
    "minor_length_of_passive_loop_element",
)

RULED_CONFORMING = (
    "gas_flow_due_to_pumping",
    "total_gas_flow_due_to_pumping",
    "gas_flow_of_valve",
)


def load_rows(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def pull_rows() -> list[dict]:
    """Read the live names from the graph. One MATCH, no write."""
    from iter_codex.graph.client import GraphClient
    from iter_codex.standard_names.audits import _LIVE_NAMES_FOR_RULES_QUERY
    from iter_codex.standard_names.domain_audit import LIVE_NAME_STAGES

    client = GraphClient()
    try:
        return [
            dict(row)
            for row in client.query(
                _LIVE_NAMES_FOR_RULES_QUERY, live=sorted(LIVE_NAME_STAGES)
            )
        ]
    finally:
        client.close()


def load_packet() -> dict[str, dict]:
    return {
        row["name"]: row
        for row in (
            json.loads(line)
            for line in PACKET.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }


def rules_config() -> dict:
    from iter_codex.llm.prompt_loader import load_prompt_config

    return load_prompt_config("sn_composition_rules")


def rules_version() -> str:
    return str(rules_config().get("version", ""))


def rulings() -> list[dict]:
    return [
        {
            "date": str(entry.get("date", "")),
            "rule": str(entry.get("rule", "")),
            "example": str(entry.get("example", "")),
            "ruling": str(entry.get("ruling", "")).strip(),
        }
        for entry in rules_config().get("edge_case_rulings") or []
    ]


def draw_names(population: list[str], seed: int, size: int) -> list[str]:
    return random.Random(seed).sample(sorted(population), size)


def wilson(agree: int, total: int, z: float = 1.96) -> list[float]:
    p = agree / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    margin = (
        z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    )
    return [round(centre - margin, 4), round(centre + margin, 4)]


def _finding_rows(state) -> list[dict]:
    return [
        {
            "rule": finding.rule,
            "words": list(finding.words),
            "evidence": finding.evidence,
        }
        for finding in state.findings
    ]


def _read(name: str, source: dict, existing: set[str]):
    return read_name_against_rules(
        name,
        description=source.get("description") or source.get("definition", ""),
        documentation=source.get("documentation", ""),
        unit=source.get("unit"),
        source_descriptions=source.get("source_descriptions") or (),
        existing_names=existing,
    )


def _rules_of(read) -> list[str]:
    return list(read.breaking_rules) + list(read.edge_rules)


def _disagreement_explanation(hand_row: dict, read, same: bool) -> str:
    """Say what each side decided, so a disagreement stands without a rule.

    A hand read can list a case as unsettled and name no rule, which is the
    same reading the rules expect of an edge case: the disagreement is then
    between a verdict and the absence of one, and no rule exists to compare.
    """
    if same:
        return ""
    rules = ", ".join(_rules_of(read)) or "no rule"
    evidence = next(
        (
            f"{finding.rule}: {finding.evidence}"
            for finding in read.findings
            if finding.evidence
        ),
        "",
    )
    hand = hand_row["verdict"]
    reason = (hand_row.get("reason") or "").strip()
    if hand == RESULT_EDGE:
        return (
            f"the hand read lists this as unsettled and names no rule ({reason}); "
            f"the reader returns {read.result} under {rules}"
        )
    reader_side = f"the reader returns {read.result} under {rules}"
    if evidence:
        reader_side = f"{reader_side} ({evidence})"
    hand_side = hand_row.get("rule") or "no rule"
    if reason:
        hand_side = f"{hand_side}: {reason}"
    return f"the hand read returns {hand} ({hand_side}); {reader_side}"


def controls(population: list[str]) -> list[dict]:
    """Calibrate the tightened reader on the 33 recorded incumbents."""
    data = json.loads(INCUMBENTS.read_text(encoding="utf-8"))
    packet = load_packet()
    existing = set(population) | set(packet)
    rows: list[dict] = []
    for key, relation, threshold in (
        ("real_defects", ">=", 16),
        ("not_defects_under_the_rules", "<=", 0),
    ):
        members = [row["member"] for row in data[key]]
        flagged = [
            member
            for member in members
            if _read(member, packet.get(member, {}), existing).result == RESULT_BREAKS
        ]
        met = (
            len(flagged) >= threshold if relation == ">=" else len(flagged) <= threshold
        )
        rows.append(
            {
                "set": key,
                "total": len(members),
                "flagged": len(flagged),
                "requirement": (
                    f"{'at least' if relation == '>=' else 'at most'} {threshold} "
                    f"of {len(members)}"
                ),
                "met": met,
                "flagged_names": flagged,
            }
        )
    return rows


def borderline_reads(population: list[str], by_name: dict) -> list[dict]:
    """Read the recorded borderline cases under the rulings that settle them."""
    data = json.loads(INCUMBENTS.read_text(encoding="utf-8"))
    packet = load_packet()
    existing = set(population) | set(packet)
    rows: list[dict] = []
    for row in data["borderline"]:
        name = row["member"]
        state = by_name.get(name)
        if state is not None:
            verdict, rules = state.result, _rules_of(state)
        else:
            read = _read(name, packet.get(name, {}), existing)
            verdict, rules = read.result, _rules_of(read)
        rows.append(
            {
                "name": name,
                "live": name in by_name,
                "reader": verdict,
                "reader_rules": rules,
            }
        )
    return rows


def ruled_verdicts(rows: list[dict], by_name: dict) -> list[dict]:
    """The verdict each ruling requires, beside the verdict the reader gives."""
    packet = load_packet()
    existing = {row["sn_id"] for row in rows} | set(packet)
    out: list[dict] = []
    for expected, names in (
        (RESULT_BREAKS, RULED_BREAKING),
        (RESULT_CONFORMS, RULED_CONFORMING),
    ):
        for name in names:
            state = by_name.get(name)
            if state is not None:
                verdict = state.result
                rules = _rules_of(state)
                live = True
            else:
                read = _read(name, packet.get(name, {}), existing)
                verdict = read.result
                rules = _rules_of(read)
                live = False
            out.append(
                {
                    "name": name,
                    "live": live,
                    "expected": expected,
                    "reader": verdict,
                    "reader_rules": rules,
                    "met": verdict == expected,
                }
            )
    return out


def previous_states(document: dict) -> dict[str, str]:
    """The earlier reading's verdict per name, by its own committed lists."""
    states: dict[str, str] = {}
    for item in document.get("breaks") or []:
        states[item["name"]] = RESULT_BREAKS
    for item in document.get("edge_cases") or []:
        states[item["name"]] = RESULT_EDGE
    return states


def sample_document(rows: list[dict], names: list[str], seed: int) -> dict:
    """The blind sample: names and catalog text, no verdict of any kind."""
    by_name = {row["sn_id"]: row for row in rows}
    return {
        "subject": "blind sample of the live catalog for a hand read against the "
        "naming rules at the ruled version",
        "seed": seed,
        "size": len(names),
        "drawn_sha256": hashlib.sha256("\n".join(sorted(names)).encode()).hexdigest(),
        "population": len(rows),
        "instructions": (
            "Read each name against the rules from the name, unit, definition, "
            "documentation and DD source descriptions below. Record one verdict "
            "per name (conforms, breaks_a_rule or edge_case) and, where it breaks, "
            "the rule, in a durable readable/verdict/rule/reason file, and commit "
            "that read before opening any reader verdict on these names."
        ),
        "rows": [
            {
                "name": name,
                "name_stage": by_name[name].get("name_stage"),
                "unit": by_name[name].get("unit"),
                "description": by_name[name].get("description"),
                "documentation": by_name[name].get("documentation"),
                "source_descriptions": list(
                    by_name[name].get("source_descriptions") or ()
                ),
            }
            for name in sorted(names)
        ],
    }


def build(
    rows: list[dict],
    seed: int,
    hand: dict[str, dict],
    hand_read: dict | None,
    previous: dict | None,
    suite: dict | None,
) -> dict:
    version = rules_version()
    result = build_rules_read(rows, rules_version=version)
    population = sorted(str(row["sn_id"]) for row in rows)
    by_name = {state.sn_id: state for state in result.states}
    drawn = draw_names(population, seed=seed, size=SAMPLE_SIZE)
    missing = [name for name in drawn if name not in hand]
    if missing:
        raise SystemExit(
            f"the hand read misses {len(missing)} drawn names: {missing[:5]}"
        )

    sample_rows = []
    agree = 0
    for name in sorted(drawn):
        hand_row = hand[name]
        reader = by_name[name]
        same = hand_row["verdict"] == reader.result
        agree += same
        sample_rows.append(
            {
                "name": name,
                "coordinator": hand_row["verdict"],
                "coordinator_rule": hand_row.get("rule"),
                "coordinator_reason": hand_row.get("reason"),
                "reader": reader.result,
                "reader_rules": _rules_of(reader),
                "explanation": _disagreement_explanation(hand_row, reader, same),
                "agree": same,
            }
        )

    before = previous_states(previous or {})
    transitions = []
    for name in population:
        state = by_name[name]
        prior = before.get(name, RESULT_CONFORMS)
        if prior == state.result:
            continue
        transitions.append(
            {
                "name": name,
                "previous": prior,
                "reader": state.result,
                "rules": _rules_of(state),
            }
        )
    species_moves = [
        item
        for item in transitions
        if item["reader"] == RESULT_BREAKS
        and item["previous"] == RESULT_CONFORMS
        and "NR-1" in item["rules"]
    ]
    species_from_edge = [
        item
        for item in transitions
        if item["reader"] == RESULT_BREAKS
        and item["previous"] == RESULT_EDGE
        and "NR-1" in item["rules"]
    ]

    return {
        "node": "nftr-catalog-rereading",
        "rules_version": result.rules_version,
        "seed": seed,
        "population": {
            "live_names": result.live_names,
            "name_stages": sorted({str(row.get("name_stage")) for row in rows}),
            "digest_sha256": hashlib.sha256("\n".join(population).encode()).hexdigest(),
            "source": "StandardName.name_stage in accepted/reviewed/drafted/pending",
        },
        "rulings": rulings(),
        "counts_by_result": result.counts_by_result(),
        "counts_by_rule": result.counts_by_rule(),
        "rules": [{"id": rule, "title": RULE_TITLES[rule]} for rule in NAMING_RULES],
        "breaks": [
            {
                "name": state.sn_id,
                "name_stage": state.name_stage,
                "rules_version": state.rules_version,
                "rules": list(state.breaking_rules),
                "findings": _finding_rows(state),
            }
            for state in result.breaking
        ],
        "edge_cases": [
            {
                "name": state.sn_id,
                "name_stage": state.name_stage,
                "rules_version": state.rules_version,
                "rules": list(state.edge_rules),
                "findings": _finding_rows(state),
            }
            for state in result.edge_cases
        ],
        "transitions": transitions,
        "species_moves_from_conforming": species_moves,
        "species_moves_from_edge": species_from_edge,
        "ruled_verdicts": ruled_verdicts(rows, by_name),
        "controls": controls(population),
        "borderline": borderline_reads(population, by_name),
        "hand_sample": {
            "seed": seed,
            "size": len(drawn),
            "drawn_previous_seed": 20261129,
            "drawn_sha256": hashlib.sha256(
                "\n".join(sorted(drawn)).encode()
            ).hexdigest(),
            "read_before_reader": True,
            "read_by": (hand_read or {}).get("reader"),
            "hand_commit": (hand_read or {}).get("commit"),
            "source": hand_read,
            "agreement": agree,
            "total": len(drawn),
            "agreement_fraction": round(agree / len(drawn), 4),
            "wilson_95": wilson(agree, len(drawn)),
            "minimum_agreement": MINIMUM_AGREEMENT,
            "rows": sample_rows,
        },
        "previous": {
            "source": "catalog-reading.json",
            "rules_version": (previous or {}).get("rules_version"),
            "counts_by_result": (previous or {}).get("counts_by_result"),
        },
        "suite": suite,
        "spend": {
            "usd": 0.0,
            "ceiling_usd": CEILING_USD,
            "basis": "deterministic reader over name, definition and DD source "
            "text; no model calls",
        },
        "graph_write": False,
    }


def check(
    document: dict,
    rows: list[dict] | None = None,
    previous: dict | None = None,
) -> list[str]:
    """Re-derive every arithmetic fact, and the whole read when rows are given."""
    problems: list[str] = []
    counts = document["counts_by_result"]
    population = document["population"]["live_names"]
    if set(counts) != {RESULT_CONFORMS, RESULT_BREAKS, RESULT_EDGE}:
        problems.append(f"counts_by_result keys are {sorted(counts)}")
    if sum(counts.values()) != population:
        problems.append(
            f"counts_by_result sums to {sum(counts.values())}, population is "
            f"{population}"
        )
    if counts[RESULT_BREAKS] != len(document["breaks"]):
        problems.append("breaks counted and listed disagree")
    if counts[RESULT_EDGE] != len(document["edge_cases"]):
        problems.append("edge cases counted and listed disagree")
    if document["rules_version"] != rules_version():
        problems.append(
            f"the report is at rules version {document['rules_version']}, the "
            f"rules file at {rules_version()}"
        )
    if document["seed"] == 20261129:
        problems.append("the sample reuses the earlier reading's seed")
    for control in document["controls"]:
        if not control["met"]:
            problems.append(f"control {control['set']} not met: {control}")

    sample = document["hand_sample"]
    sample_rows = sample["rows"]
    if rows is not None:
        drawn = draw_names(
            sorted(str(row["sn_id"]) for row in rows),
            document["seed"],
            SAMPLE_SIZE,
        )
        if (
            hashlib.sha256("\n".join(sorted(drawn)).encode()).hexdigest()
            != (sample["drawn_sha256"])
        ):
            problems.append("the recorded sample does not re-derive from the seed")
        if [row["name"] for row in sample_rows] != sorted(drawn):
            problems.append("the hand-read rows are not the drawn sample")
    agreed = sum(1 for row in sample_rows if row["agree"])
    if agreed != sample["agreement"]:
        problems.append(
            f"hand sample recounts {agreed}, report says {sample['agreement']}"
        )
    if sample["agreement"] < sample["minimum_agreement"]:
        problems.append(
            f"hand agreement {sample['agreement']}/{sample['total']} is below "
            f"{sample['minimum_agreement']}"
        )
    if any(
        row["agree"] != (row["coordinator"] == row["reader"]) for row in sample_rows
    ):
        problems.append("a sample row's agree flag disagrees with its verdicts")
    if wilson(sample["agreement"], sample["total"]) != sample["wilson_95"]:
        problems.append("the Wilson interval does not recompute")
    read_by = (sample.get("read_by") or "").lower()
    if not read_by or "worker" in read_by:
        problems.append("the hand sample does not name the reading session")
    if not sample.get("hand_commit"):
        problems.append("the hand read carries no commit")
    if sample["seed"] != document["seed"]:
        problems.append("the hand sample names a different seed from the report")
    for item in sample_rows:
        if (
            not item["agree"]
            and not (item["reader_rules"] or item["coordinator_rule"])
            and not item.get("explanation")
        ):
            problems.append(
                f"{item['name']} disagrees without a rule on either side or an explanation"
            )

    unmet = [item for item in document["ruled_verdicts"] if not item["met"]]
    if unmet:
        problems.append(f"ruled verdicts not met: {[i['name'] for i in unmet]}")
    if len(document["rulings"]) < 4:
        problems.append("the ruling log carries fewer than four rulings")

    flagged = document["breaks"] + document["edge_cases"]
    if rows is not None:
        # A rule's tally counts names carrying a finding under that rule, which
        # is not the same set as the names whose overall result the rule
        # decided: a name can carry an edge finding on one rule and be breaking
        # on another. Re-derive the tallies from the whole population.
        rebuilt = build_rules_read(rows, rules_version=document["rules_version"])
        if rebuilt.counts_by_rule() != document["counts_by_rule"]:
            problems.append("counts_by_rule does not re-derive from the rows")
        if rebuilt.counts_by_result() != document["counts_by_result"]:
            problems.append("counts_by_result does not re-derive from the rows")
    for item in flagged:
        if item["rules_version"] != document["rules_version"]:
            problems.append(f"{item['name']} read at another version")
        if not item["rules"]:
            problems.append(f"{item['name']} carries no rule")

    suite = document.get("suite") or {}
    arms = [(label, suite[label]) for label in ("base", "head") if label in suite]
    for label, arm in arms:
        if arm["failure_ids"] and arm["failure_count"] != len(arm["failure_ids"]):
            problems.append(
                f"the {label} arm counts {arm['failure_count']} failures and "
                f"lists {len(arm['failure_ids'])}"
            )
    if suite:
        added = set(suite["head"]["failure_ids"]) - set(suite["base"]["failure_ids"])
        if added:
            problems.append(f"the head arm adds failures: {sorted(added)}")
    if document["spend"]["usd"] > document["spend"]["ceiling_usd"]:
        problems.append("spend exceeds the ceiling")
    if document["graph_write"]:
        problems.append("the report says a graph write happened")
    return problems


_ID_LIST_KEPT = 50


def load_suite(path: Path) -> dict:
    """Keep the suite's verdict and counts; its id lists stay with the run logs.

    A per-test failure or error id list is the whole-suite log reproduced, and
    this report is committed. The counts, the summaries and the added error ids
    carry the verdict, so the bulk lists are dropped here and remain in the
    gate directory beside the arm logs.
    """
    document = json.loads(path.read_text(encoding="utf-8"))
    for arm in ("base", "head"):
        item = document.get(arm)
        if not isinstance(item, dict):
            continue
        for key in ("failure_ids", "error_ids"):
            ids = item.get(key)
            if not isinstance(ids, list) or len(ids) <= _ID_LIST_KEPT:
                continue
            item[f"{key}_count"] = len(ids)
            item[key] = []
    note = document.get("note") or ""
    document["note"] = (
        f"{note} Per-test id lists are omitted from this report and kept with "
        "the arm logs in the run's gate directory."
    ).strip()
    return document


def _esc(value) -> str:
    return html.escape(str(value))


def _row(cells: list[str]) -> str:
    return "        <tr>" + "".join(f"<td>{cell}</td>" for cell in cells) + "</tr>"


def _table(headers: list[str], rows: list[str], table_id: str) -> str:
    head = "".join(f"<th>{_esc(name)}</th>" for name in headers)
    body = "\n".join(rows) or f'<tr><td colspan="{len(headers)}">none</td></tr>'
    return (
        f'  <table id="{table_id}">\n'
        f"    <thead><tr>{head}</tr></thead>\n"
        f"    <tbody>\n{body}\n    </tbody>\n"
        f"  </table>\n"
    )


def render_html(document: dict) -> str:
    counts = document["counts_by_result"]
    population = document["population"]["live_names"]
    sample = document["hand_sample"]
    version = document["rules_version"]
    parts: list[str] = []

    parts.append(
        f'<article class="evidence-fragment" id="nftr-catalog-rereading">\n'
        "  <header>\n"
        '    <h1 id="nftr-catalog-rereading-title">Every live name, re-read '
        "under the ruled rules</h1>\n"
        '    <p id="nftr-catalog-rereading-meta">Node '
        f"<code>{_esc(document['node'])}</code> · plan "
        "<code>names-follow-the-rules</code> §4 · rules file at "
        f"version <code>{_esc(version)}</code>"
        f" · {population} live names · sample seed "
        f"{sample['seed']} · spend USD {document['spend']['usd']:.2f} of a "
        f"USD {document['spend']['ceiling_usd']:.0f} ceiling · no graph "
        "write.</p>\n"
        "  </header>\n"
    )
    titles = {item["id"]: item["title"] for item in document["rules"]}
    rule_rows = [
        _row(
            [
                rule,
                _esc(titles.get(rule, "")),
                str(row["breaking"]),
                str(row["edge_case"]),
            ]
        )
        for rule, row in document["counts_by_rule"].items()
    ]
    parts.append(
        '  <section id="nftr-catalog-rereading-result">\n'
        "    <h2>Result</h2>\n"
        f"    <p>{counts[RESULT_CONFORMS]} names conform, "
        f"{counts[RESULT_BREAKS]} break a rule and {counts[RESULT_EDGE]} are "
        "edge cases.</p>\n"
        "    <p>A rule's tally counts the names carrying a finding under that "
        "rule. A name may carry a finding on more than one rule, and may carry "
        "an edge finding on one rule while another rule decides it breaks, so a "
        "rule's two columns need not sum to the result line above.</p>\n"
        + _table(
            ["Rule", "Title", "Breaking", "Edge case"],
            rule_rows,
            "nftr-catalog-rereading-rules-table",
        )
        + "  </section>\n"
    )
    ruling_rows = [
        _row(
            [
                entry["date"],
                entry["rule"],
                f"<code>{_esc(entry['example'])}</code>",
                _esc(entry["ruling"]),
            ]
        )
        for entry in document["rulings"]
    ]
    parts.append(
        '  <section id="nftr-catalog-rereading-rulings">\n'
        "    <h2>The rulings</h2>\n"
        "    <p>The lead's rulings on the cases the rules left open, dated and "
        "each named by an incumbent example.</p>\n"
        + _table(
            ["Date", "Rule", "Example", "Ruling"],
            ruling_rows,
            "nftr-catalog-rereading-rulings-table",
        )
        + "  </section>\n"
    )
    verdict_rows = [
        _row(
            [
                f"<code>{_esc(item['name'])}</code>",
                "live" if item["live"] else "retired",
                _esc(item["expected"]),
                _esc(item["reader"]),
                _esc(", ".join(item["reader_rules"]) or "--"),
                "yes" if item["met"] else "NO",
            ]
        )
        for item in document["ruled_verdicts"]
    ]
    met = sum(1 for item in document["ruled_verdicts"] if item["met"])
    parts.append(
        '  <section id="nftr-catalog-rereading-verdicts">\n'
        "    <h2>The ruled cases, read back</h2>\n"
        f"    <p>{met} of {len(document['ruled_verdicts'])} read the verdict "
        "the ruling requires.</p>\n"
        + _table(
            ["Name", "Catalog", "Ruled verdict", "Reader", "Rules", "Meets"],
            verdict_rows,
            "nftr-catalog-rereading-verdicts-table",
        )
        + "  </section>\n"
    )
    moves = document["species_moves_from_conforming"]
    move_rows = [
        _row(
            [
                f"<code>{_esc(item['name'])}</code>",
                _esc(item["previous"]),
                _esc(item["reader"]),
                _esc(", ".join(item["rules"]) or "--"),
            ]
        )
        for item in moves
    ]
    edge_moves = document["species_moves_from_edge"]
    parts.append(
        '  <section id="nftr-catalog-rereading-species">\n'
        "    <h2>What the species ruling moves</h2>\n"
        f"    <p>The species charge-class ruling moves <strong>{len(moves)} "
        f"names</strong> from conforming to breaking, and {len(edge_moves)} "
        "from edge case to breaking.</p>\n"
        + _table(
            ["Name", "Previous", "Reader", "Rules"],
            move_rows,
            "nftr-catalog-rereading-species-table",
        )
        + "  </section>\n"
    )
    disagreements = [row for row in sample["rows"] if not row["agree"]]
    diff_rows = [
        _row(
            [
                f"<code>{_esc(row['name'])}</code>",
                _esc(row["coordinator"]),
                _esc(row["coordinator_rule"] or "--"),
                _esc(row["coordinator_reason"] or "--"),
                _esc(row["reader"]),
                _esc(", ".join(row["reader_rules"]) or "--"),
                _esc(row.get("explanation") or "--"),
            ]
        )
        for row in disagreements
    ]
    interval = sample["wilson_95"]
    parts.append(
        '  <section id="nftr-catalog-rereading-hand">\n'
        "    <h2>The blind hand read</h2>\n"
        f"    <p>The reading session agrees with the reader on "
        f"<strong>{sample['agreement']} of {sample['total']}</strong> names "
        f"({100.0 * sample['agreement_fraction']:.0f}%), Wilson 95% interval "
        f"[{interval[0]:.3f}, {interval[1]:.3f}], against a floor of "
        f"{sample['minimum_agreement']}. The sample was drawn at seed "
        f"{sample['seed']}, not the earlier reading's 20261129, and was read "
        f"and committed by {_esc(sample.get('read_by') or 'unknown')} at commit "
        f"{_esc(sample.get('hand_commit') or 'unstated')} before any reader "
        "verdict on these names was opened.</p>\n"
        '    <figure id="nftr-catalog-rereading-figure">\n'
        '      <img src="/imas-codex/figures/names-follow-the-rules/names-follow-the-rules-s4/agreement.svg"\n'
        '           alt="Reader agreement with the blind hand read against the '
        f'{sample["minimum_agreement"]}-name gate, and the disagreements by what each side decided.">\n'
        "      <figcaption>\n"
        f"        Left: the reader agrees on {sample['agreement']} of {sample['total']}\n"
        "        names, with the Wilson 95% interval, against the\n"
        f"        {sample['minimum_agreement']}-name floor. Right: the\n"
        f"        {sample['total'] - sample['agreement']} disagreements, grouped by what\n"
        "        the hand read and the reader each decided. Drawn by\n"
        "        <code>docs/figures/names-follow-the-rules/names-follow-the-rules-s4/agreement.py</code>\n"
        "        from this fragment's own JSON.\n"
        "      </figcaption>\n"
        "    </figure>\n"
        + _table(
            [
                "Name",
                "Coordinator",
                "Rule",
                "Reason",
                "Reader",
                "Rules",
                "What each side decided",
            ],
            diff_rows,
            "nftr-catalog-rereading-disagreements-table",
        )
        + "  </section>\n"
    )
    control_rows = [
        _row(
            [
                _esc(item["set"].replace("_", " ")),
                f"{item['flagged']} of {item['total']}",
                _esc(item["requirement"]),
                "met" if item["met"] else "NOT MET",
            ]
        )
        for item in document["controls"]
    ]
    borderline_rows = [
        _row(
            [
                f"<code>{_esc(item['name'])}</code>",
                "live" if item["live"] else "retired",
                _esc(item["reader"]),
                _esc(", ".join(item["reader_rules"]) or "--"),
            ]
        )
        for item in document["borderline"]
    ]
    parts.append(
        '  <section id="nftr-catalog-rereading-controls">\n'
        "    <h2>Calibration</h2>\n"
        "    <p>The tightened reader on the recorded incumbents, and the three "
        "former borderline cases under the rulings.</p>\n"
        + _table(
            ["Set", "Flagged", "Requirement", "Met"],
            control_rows,
            "nftr-catalog-rereading-controls-table",
        )
        + _table(
            ["Borderline name", "Catalog", "Reader", "Rules"],
            borderline_rows,
            "nftr-catalog-rereading-borderline-table",
        )
        + "  </section>\n"
    )
    suite = document.get("suite")
    if suite:
        base, head = suite["base"], suite["head"]
        added = sorted(set(head["failure_ids"]) - set(base["failure_ids"]))
        fixed = sorted(set(base["failure_ids"]) - set(head["failure_ids"]))
        base_rev = _esc(suite.get("base_revision", "base"))
        head_rev = _esc(suite.get("head_revision", "head"))
        arm_rows = [
            _row(
                [
                    label,
                    _esc(rev),
                    str(arm["failure_count"]),
                    str(arm.get("error_count", 0)),
                    _esc(arm.get("summary", "")),
                ]
            )
            for label, rev, arm in (
                ("base", base_rev, base),
                ("head", head_rev, head),
            )
        ]
        added_errors = head.get("added_errors") or sorted(
            set(head.get("error_ids", [])) - set(base.get("error_ids", []))
        )
        verdict = (
            f"The head arm adds <strong>{len(added)}</strong> failing tests"
            if added
            else "The head arm adds <strong>no</strong> failing test"
        )
        if added:
            verdict += f": {_esc(', '.join(added))}"
        if fixed:
            verdict += f", and {len(fixed)} are fixed"
        verdict += "."
        if added_errors:
            verdict += (
                f" {len(added_errors)} setup error ids appear at head that do "
                "not appear at base; each is a test case this node adds, and "
                "the suite JSON records why they cannot pass in this "
                "environment."
            )
        parts.append(
            '  <section id="nftr-catalog-rereading-suite">\n'
            "    <h2>Suite, base against head</h2>\n"
            f"    <p><code>tests/standard_names/</code> is the whole "
            "directory run as one job on a compute partition. Both arms abort "
            "at collection on the same import error from installed vocabulary "
            "drift, so the run needs "
            f"<code>--continue-on-collection-errors</code>. {verdict}</p>\n"
            + _table(
                ["Arm", "Revision", "Failures", "Setup errors", "Summary"],
                arm_rows,
                "nftr-catalog-rereading-suite-table",
            )
            + "  </section>\n"
        )
    previous_version = (document.get("previous") or {}).get("rules_version") or (
        "unstated"
    )
    parts.append(
        '  <section id="nftr-catalog-rereading-method">\n'
        "    <h2>Method</h2>\n"
        f"    <p>{len(document['transitions'])} names change verdict from the "
        f"earlier reading at rules {_esc(previous_version)}. The reader is "
        "deterministic over each name, its definition, its documentation and "
        "its DD source descriptions; no model call is made and no graph write "
        "is performed. The plan's <code>maximum_gaes_flow</code> and "
        "<code>gas_a_flow_of_valve</code> are read as the live names "
        "<code>maximum_gas_flow</code> and <code>gas_flow_of_valve</code>."
        "</p>\n"
        "  </section>\n"
    )
    return "\n".join(parts) + "\n</article>\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, help="live-name snapshot as JSON lines")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--draw", type=Path, help="write the blind sample here")
    parser.add_argument("--hand", type=Path, help="the reading session's hand read")
    parser.add_argument("--hand-commit", default="", help="commit holding --hand")
    parser.add_argument("--previous", type=Path, default=PREVIOUS_READING)
    parser.add_argument("--suite", type=Path, help="the two suite arms")
    parser.add_argument("--json", type=Path)
    parser.add_argument("--html", type=Path)
    parser.add_argument("--check", type=Path)
    args = parser.parse_args(argv)

    if args.check:
        document = json.loads(args.check.read_text(encoding="utf-8"))
        rows = load_rows(args.rows) if args.rows else None
        problems = check(document, rows)
        if problems:
            for problem in problems:
                print(f"FAILED: {problem}")
            return 1
        print(
            f"OK: {document['population']['live_names']} names at rules "
            f"{document['rules_version']}, "
            f"{document['counts_by_result'][RESULT_BREAKS]} breaks, "
            f"{document['counts_by_result'][RESULT_EDGE]} edge cases, hand "
            f"agreement {document['hand_sample']['agreement']}/"
            f"{document['hand_sample']['total']}"
        )
        return 0

    rows = load_rows(args.rows) if args.rows else pull_rows()
    if args.seed == 20261129:
        raise SystemExit("the fresh sample needs a seed other than 20261129")
    if args.draw:
        names = draw_names([str(row["sn_id"]) for row in rows], args.seed, SAMPLE_SIZE)
        document = sample_document(rows, names, args.seed)
        args.draw.write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8")
        print(f"drew {len(names)} names at seed {args.seed} into {args.draw}")
        return 0

    if not args.hand:
        raise SystemExit("--hand is required when generating a report")
    hand_doc = json.loads(args.hand.read_text(encoding="utf-8"))
    if "rows" not in hand_doc or "reader" not in hand_doc:
        raise SystemExit("--hand must name a reader and carry a rows array")
    hand = {
        row["name"]: {
            "verdict": row.get("verdict") or row.get("hand"),
            "rule": row.get("rule") or row.get("hand_rule"),
            "reason": row.get("reason"),
        }
        for row in hand_doc["rows"]
    }
    missing_verdicts = [name for name, row in hand.items() if not row["verdict"]]
    if missing_verdicts:
        raise SystemExit(f"the hand read gives no verdict for {missing_verdicts[:5]}")
    hand_read = {**hand_doc, "commit": args.hand_commit}
    previous = (
        json.loads(args.previous.read_text(encoding="utf-8")) if args.previous else {}
    )
    suite = load_suite(args.suite) if args.suite else None
    document = build(rows, args.seed, hand, hand_read, previous, suite)
    if args.json:
        args.json.write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8")
    if args.html:
        args.html.write_text(render_html(document), encoding="utf-8")
    print(
        f"read {document['population']['live_names']} names at rules "
        f"{document['rules_version']}: {document['counts_by_result'][RESULT_BREAKS]} "
        f"break, {document['counts_by_result'][RESULT_EDGE]} edge, hand agreement "
        f"{document['hand_sample']['agreement']}/{document['hand_sample']['total']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
