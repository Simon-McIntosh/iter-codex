"""Read every live standard name against the adopted naming rules.

The evidence driver for the catalog reading. It reads every live standard name
(the four non-superseded stages) against the seven rules at one recorded
version, calibrates the reader on the 33 held-out incumbents whose verdicts are
already recorded, and scores it against the blind 100-name sample the
coordinating session read by hand before the reader ran on it.

Usage::

    uv run python docs/evidence/fragments/names-follow-the-rules/catalog-reading.py \\
        --rows live-names.jsonl \\
        --hand catalog-reading-coordinator-hand-read.json --hand-commit <sha> \\
        --agreement catalog-reading-coordinator-agreement.json \\
        --agreement-commit <sha> \\
        --json catalog-reading.json --html catalog-reading.html

    # re-derive every count from the committed report and refuse on a mismatch
    uv run python docs/evidence/fragments/names-follow-the-rules/catalog-reading.py \\
        --check catalog-reading.json [--rows live-names.jsonl]

``--rows`` is the full live-name snapshot (name, definition, documentation,
unit, DD source descriptions and live children per name). It is written to the
run directory rather than the repository because it carries every definition at
full length. Without ``--rows`` the names are read from the graph, read-only.

``--hand`` is the coordinating session's blind read of the drawn sample, taken
before it opened any reader verdict and committed with it. Its rows are copied
into the report, so the record does not depend on any scratch file surviving.
``--worker-read`` is optional and kept apart: it is the worker's own read, and
the report labels it as such rather than calling it the hand read.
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

SEED = 20261129
SAMPLE_SIZE = 100
CEILING_USD = 10.0

CONTROL_ROOT = REPO_ROOT / "docs/evidence/fragments/sn-case-file-generation"
INCUMBENTS = CONTROL_ROOT / "incumbent-failures-under-codified-rules.json"
PACKET = CONTROL_ROOT / "benchmark-second-round-packet.jsonl"


def rules_version() -> str:
    from iter_codex.llm.prompt_loader import composition_rules_version

    return composition_rules_version() or "unknown"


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


def draw(population: list[str], seed: int = SEED, size: int = SAMPLE_SIZE) -> list[str]:
    return random.Random(seed).sample(sorted(population), size)


def controls(population: list[str]) -> list[dict]:
    """Calibrate the reader on the 33 incumbents whose verdicts are recorded."""
    data = json.loads(INCUMBENTS.read_text(encoding="utf-8"))
    packet = {
        row["name"]: row
        for row in (
            json.loads(line)
            for line in PACKET.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }
    population_set = set(population) | set(packet)
    rows: list[dict] = []
    for key, relation, threshold in (
        ("real_defects", ">=", 15),
        ("not_defects_under_the_rules", "<=", 2),
    ):
        members = [row["member"] for row in data[key]]
        flagged = []
        for member in members:
            source = packet.get(member, {})
            read = read_name_against_rules(
                member,
                description=source.get("definition", ""),
                documentation=source.get("documentation", ""),
                unit=source.get("unit"),
                source_descriptions=source.get("source_descriptions") or (),
                existing_names=population_set,
            )
            if read.result == RESULT_BREAKS:
                flagged.append(member)
        met = (
            len(flagged) >= threshold if relation == ">=" else len(flagged) <= threshold
        )
        rows.append(
            {
                "set": key,
                "total": len(members),
                "flagged": len(flagged),
                "requirement": f"{'at least' if relation == '>=' else 'at most'} "
                f"{threshold} of {len(members)}",
                "met": met,
                "flagged_names": flagged,
            }
        )
    return rows


def borderline_names() -> list[str]:
    data = json.loads(INCUMBENTS.read_text(encoding="utf-8"))
    return [row["member"] for row in data["borderline"]]


def borderline_reads(population: list[str], by_name: dict) -> list[dict]:
    """Read the recorded borderline cases, live or retired, against the rules."""
    packet = {
        row["name"]: row
        for row in (
            json.loads(line)
            for line in PACKET.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }
    existing = set(population) | set(packet)
    rows: list[dict] = []
    for name in borderline_names():
        if name in by_name:
            state = by_name[name]
            result, rules = state.result, list(state.edge_rules)
        else:
            source = packet.get(name, {})
            read = read_name_against_rules(
                name,
                description=source.get("definition", ""),
                unit=source.get("unit"),
                source_descriptions=source.get("source_descriptions") or (),
                existing_names=existing,
            )
            result, rules = read.result, list(read.edge_rules)
        rows.append(
            {
                "name": name,
                "live": name in by_name,
                "reader": result,
                "reader_rules": rules,
            }
        )
    return rows


def wilson(agree: int, total: int, z: float = 1.96) -> list[float]:
    """Wilson score interval for a proportion."""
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


def _worker_read(
    sample_rows: list[dict], verdicts: dict[str, str] | None
) -> dict | None:
    """The worker's own read of the sample, scored for comparison only.

    It is kept apart from the hand read on purpose: the hand read is the
    coordinating session's, taken blind before any reader verdict existed.
    """
    if not verdicts:
        return None
    agreed = sum(1 for row in sample_rows if verdicts.get(row["name"]) == row["reader"])
    total = len(sample_rows)
    return {
        "label": "the worker's own read of the same names, scored against the "
        "reader for comparison; this is not the hand read",
        "agreement": agreed,
        "total": total,
        "agreement_fraction": round(agreed / total, 4),
        "wilson_95": wilson(agreed, total),
    }


def build(
    rows: list[dict],
    drawn: list[str],
    hand: dict[str, dict],
    version: str,
    hand_read: dict | None = None,
    worker_verdicts: dict[str, str] | None = None,
    suite: dict | None = None,
) -> dict:
    result = build_rules_read(rows, rules_version=version)
    population = sorted(str(row["sn_id"]) for row in rows)
    by_name = {state.sn_id: state for state in result.states}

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
                "reader_rules": list(reader.breaking_rules) + list(reader.edge_rules),
                "agree": same,
            }
        )

    return {
        "node": "nftr-catalog-reading",
        "rules_version": result.rules_version,
        "population": {
            "live_names": result.live_names,
            "name_stages": sorted({str(row.get("name_stage")) for row in rows}),
            "digest_sha256": hashlib.sha256("\n".join(population).encode()).hexdigest(),
            "source": "StandardName.name_stage in accepted/reviewed/drafted/pending",
        },
        "rules": [{"id": rule, "title": RULE_TITLES[rule]} for rule in NAMING_RULES],
        "counts_by_result": result.counts_by_result(),
        "counts_by_rule": result.counts_by_rule(),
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
        "borderline": borderline_reads(population, by_name),
        "controls": controls(population),
        "hand_sample": {
            "seed": SEED,
            "size": len(drawn),
            "drawn_sha256": hashlib.sha256(
                "\n".join(sorted(drawn)).encode()
            ).hexdigest(),
            "read_before_reader": True,
            "read_by": (hand_read or {}).get("reader"),
            "source": hand_read,
            "agreement": agree,
            "total": len(drawn),
            "agreement_fraction": round(agree / len(drawn), 4),
            "wilson_95": wilson(agree, len(drawn)),
            "rows": sample_rows,
        },
        "worker_read": _worker_read(sample_rows, worker_verdicts),
        "suite": suite,
        "spend": {
            "usd": 0.0,
            "ceiling_usd": CEILING_USD,
            "basis": "deterministic reader over name, definition and DD source "
            "text; no model calls",
        },
        "graph_write": False,
    }


def check(document: dict, rows: list[dict] | None = None) -> list[str]:
    """Re-derive every arithmetic fact, and the whole read when rows are given."""
    problems: list[str] = []
    counts = document["counts_by_result"]
    population = document["population"]["live_names"]
    if set(counts) != {RESULT_CONFORMS, RESULT_BREAKS, RESULT_EDGE}:
        problems.append(f"counts_by_result keys are {sorted(counts)}")
    if sum(counts.values()) != population:
        problems.append(
            f"counts_by_result sums to {sum(counts.values())}, population is {population}"
        )
    if counts[RESULT_BREAKS] != len(document["breaks"]):
        problems.append(
            f"{counts[RESULT_BREAKS]} breaks counted, {len(document['breaks'])} listed"
        )
    if counts[RESULT_EDGE] != len(document["edge_cases"]):
        problems.append(
            f"{counts[RESULT_EDGE]} edge cases counted, "
            f"{len(document['edge_cases'])} listed"
        )
    flagged = document["breaks"] + document["edge_cases"]
    for rule, row in document["counts_by_rule"].items():
        listed = sum(1 for item in flagged if rule in item["rules"])
        if listed != row["breaking"] + row["edge_case"]:
            problems.append(
                f"{rule} counts {row['breaking'] + row['edge_case']}, "
                f"{listed} names carry it"
            )
    for item in flagged:
        if item["rules_version"] != document["rules_version"]:
            problems.append(
                f"{item['name']} read at {item['rules_version']}, "
                f"report says {document['rules_version']}"
            )
        if not item["rules"]:
            problems.append(f"{item['name']} carries no rule")
    for control in document["controls"]:
        if not control["met"]:
            problems.append(f"control {control['set']} not met: {control}")
    for item in document["borderline"]:
        if item["reader"] != RESULT_EDGE:
            problems.append(
                f"borderline case {item['name']} reads {item['reader']}, not "
                "edge_case: the reader decided a case the rules leave open"
            )
    sample = document["hand_sample"]
    agreed = sum(1 for row in sample["rows"] if row["agree"])
    if agreed != sample["agreement"]:
        problems.append(
            f"hand sample recounts {agreed}, report says {sample['agreement']}"
        )
    if any(
        row["agree"] != (row["coordinator"] == row["reader"]) for row in sample["rows"]
    ):
        problems.append("a sample row's agree flag disagrees with its verdicts")
    expected = wilson(sample["agreement"], sample["total"])
    if expected != sample["wilson_95"]:
        problems.append(f"Wilson interval recomputes to {expected}")
    read_by = (sample.get("read_by") or "").lower()
    if not read_by or "worker" in read_by:
        problems.append(
            "the hand sample does not name the coordinating session that read it"
        )
    recorded = (sample.get("source") or {}).get("recorded_agreement")
    if recorded:
        disagreements = sum(1 for row in sample["rows"] if not row["agree"])
        if recorded["agreement"] != sample["agreement"]:
            problems.append(
                f"the recorded agreement is {recorded['agreement']}, this read "
                f"gives {sample['agreement']}"
            )
        if [round(value, 3) for value in recorded["wilson_95"]] != [
            round(value, 3) for value in sample["wilson_95"]
        ]:
            problems.append(
                f"the recorded interval is {recorded['wilson_95']}, this read "
                f"gives {sample['wilson_95']}"
            )
        if recorded["disagreement_count"] != disagreements:
            problems.append(
                f"the recorded disagreement count is "
                f"{recorded['disagreement_count']}, this read gives {disagreements}"
            )
        if any(
            row["coordinator"] == RESULT_BREAKS and not row["coordinator_rule"]
            for row in sample["rows"]
        ):
            problems.append("a break the coordinator records names no rule")
    suite = document.get("suite")
    for label, arm in (suite or {}).items():
        if arm["failure_count"] != len(arm["failure_ids"]):
            problems.append(
                f"the {label} arm counts {arm['failure_count']} failures and "
                f"lists {len(arm['failure_ids'])}"
            )
        log = Path(arm["log_path"])
        if log.exists():
            lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
            if not lines or f"revision {arm['revision']} tree" not in lines[0]:
                problems.append(
                    f"the {label} arm's log does not open with the revision "
                    f"{arm['revision']} it is recorded at"
                )
            if not lines or lines[-1].strip() != f"EXIT={arm['exit_status']}":
                problems.append(
                    f"the {label} arm's log does not end with EXIT={arm['exit_status']}"
                )
            listed = {
                line.split(" ", 1)[1].split(" - ")[0].strip()
                for line in lines
                if line.startswith("FAILED ")
            }
            if listed != set(arm["failure_ids"]):
                problems.append(
                    f"the {label} arm's log lists {len(listed)} failed tests, the "
                    f"record lists {len(arm['failure_ids'])}"
                )
    if document["spend"]["usd"] > document["spend"]["ceiling_usd"]:
        problems.append("spend exceeds the ceiling")
    if document["graph_write"]:
        problems.append("the report says a graph write happened")
    if document["rules_version"] != rules_version():
        problems.append(
            f"report is at rules version {document['rules_version']}, the rules "
            f"file is at {rules_version()}: a ruling raised the version and the "
            "affected names must be re-read"
        )

    if rows is not None:
        hand = {
            row["name"]: {
                "verdict": row["coordinator"],
                "rule": row["coordinator_rule"],
                "reason": row["coordinator_reason"],
            }
            for row in sample["rows"]
        }
        reread = build(
            rows,
            [row["name"] for row in sample["rows"]],
            hand,
            document["rules_version"],
            hand_read=sample.get("source"),
        )
        for key in ("counts_by_result", "counts_by_rule"):
            if reread[key] != document[key]:
                problems.append(f"re-reading the rows changes {key}")
        if [item["name"] for item in reread["breaks"]] != [
            item["name"] for item in document["breaks"]
        ]:
            problems.append("re-reading the rows changes the break set")
        if [item["name"] for item in reread["edge_cases"]] != [
            item["name"] for item in document["edge_cases"]
        ]:
            problems.append("re-reading the rows changes the edge-case set")
    return problems


def _break_rows(document: dict) -> str:
    rows = []
    for item in sorted(document["breaks"], key=lambda entry: entry["name"]):
        evidence = "; ".join(
            f"{finding['rule']}: {finding['evidence'][:200]}"
            for finding in item["findings"]
            if finding["rule"] in item["rules"]
        )
        rows.append(
            f"        <tr><td><code>{item['name']}</code></td>"
            f"<td>{', '.join(item['rules'])}</td><td>{evidence}</td></tr>"
        )
    return "\n".join(rows)


def _edge_rows(document: dict) -> str:
    rows = []
    for item in sorted(document["edge_cases"], key=lambda entry: entry["name"]):
        evidence = item["findings"][0]["evidence"][:200] if item["findings"] else ""
        rows.append(
            f"        <tr><td><code>{item['name']}</code></td>"
            f"<td>{', '.join(item['rules'])}</td><td>{evidence}</td></tr>"
        )
    return "\n".join(rows)


def _suite_html(document: dict) -> str:
    suite = document.get("suite")
    if not suite:
        return ""
    base, head = suite["base"], suite["head"]
    added = sorted(set(head["failure_ids"]) - set(base["failure_ids"]))
    fixed = sorted(set(base["failure_ids"]) - set(head["failure_ids"]))
    arm_rows = "\n".join(
        f"        <tr><td>{label}</td><td><code>{arm['revision'][:12]}</code></td>"
        f"<td>{arm['failure_count']}</td><td>exit {arm['exit_status']}</td></tr>"
        for label, arm in (("base", base), ("head", head))
    )
    if added:
        verdict = (
            f"{len(added)} failure{'s' if len(added) != 1 else ''} added by this "
            f"change: {', '.join(added)}"
        )
    else:
        verdict = "no failure id is added by this change" + (
            f" and {len(fixed)} are fixed" if fixed else ""
        )
    return f"""  <section id="nftr-catalog-reading-suite">
    <h2>Suite, base against head</h2>
    <p id="nftr-catalog-reading-suite-prose">
      <code>tests/standard_names/</code> run twice in one job, once from an
      archive of the base revision and once at the head the change was gated at, so the two
      arms differ only by this change. Base
      <code>{base["revision"]}</code>: <strong>{base["failure_count"]}</strong>
      failures, exit {base["exit_status"]}. Head
      <code>{head["revision"]}</code>: <strong>{head["failure_count"]}</strong>
      failures, exit {head["exit_status"]}. {verdict}.
    </p>
    <table id="nftr-catalog-reading-suite-table">
      <thead><tr><th>Arm</th><th>Revision</th><th>Failures</th><th>Result</th></tr></thead>
      <tbody>
{arm_rows}
      </tbody>
    </table>
  </section>
"""


def render_html(document: dict) -> str:
    counts = document["counts_by_result"]
    population = document["population"]["live_names"]
    sample = document["hand_sample"]
    pct = {key: 100.0 * value / population for key, value in counts.items()}
    version = document["rules_version"]

    rule_rows = "\n".join(
        f"        <tr><td>{rule}</td><td>{RULE_TITLES[rule]}</td>"
        f"<td>{row['breaking']}</td><td>{row['edge_case']}</td></tr>"
        for rule, row in document["counts_by_rule"].items()
    )
    control_rows = "\n".join(
        f"        <tr><td>{c['set'].replace('_', ' ')}</td><td>{c['flagged']} of "
        f"{c['total']}</td><td>{c['requirement']}</td>"
        f"<td>{'met' if c['met'] else 'NOT MET'}</td></tr>"
        for c in document["controls"]
    )
    disagreements = [row for row in sample["rows"] if not row["agree"]]
    diff_rows = (
        "\n".join(
            f"        <tr><td><code>{r['name']}</code></td>"
            f"<td>{r['coordinator']}</td>"
            f"<td>{r['coordinator_rule'] or '--'}</td>"
            f"<td>{r['coordinator_reason'] or '--'}</td>"
            f"<td>{r['reader']}</td>"
            f"<td>{', '.join(r['reader_rules']) or '--'}</td></tr>"
            for r in disagreements
        )
        or "        <tr><td colspan='6'>none</td></tr>"
    )
    source = sample.get("source") or {}
    recorded = source.get("recorded_agreement") or {}
    worker = document.get("worker_read")
    worker_line = (
        f" The worker's own read of the same {worker['total']} names, kept "
        f"separate and not called the hand read, agrees with the reader on "
        f"{worker['agreement']} of {worker['total']}."
        if worker
        else ""
    )
    borderline_rows = "\n".join(
        f"        <tr><td><code>{b['name']}</code></td><td>{b['reader']}</td>"
        f"<td>{', '.join(b['reader_rules']) or '--'}</td>"
        f"<td>{'yes' if b['live'] else 'retired'}</td></tr>"
        for b in document["borderline"]
    )

    figure = (
        "/imas-codex/figures/names-follow-the-rules/nftr-catalog-reading/"
        "catalog-reading.svg"
    )
    return f"""<article class="evidence-fragment" id="nftr-catalog-reading">
  <header>
    <h1 id="nftr-catalog-reading-title">Every live standard name, read against the rules</h1>
    <p id="nftr-catalog-reading-meta">
      Node <code>nftr-catalog-reading</code> · plan <code>names-follow-the-rules</code>
      §2 · rules file at version <code>{version}</code> · {population} live
      names · spend USD {document["spend"]["usd"]:.2f} of a USD
      {document["spend"]["ceiling_usd"]:.0f} ceiling · no graph write.
    </p>
  </header>

  <section id="nftr-catalog-reading-result">
    <h2>Result</h2>
    <p id="nftr-catalog-reading-counts">
      <strong>{counts[RESULT_CONFORMS]}</strong> conform ({pct[RESULT_CONFORMS]:.1f}%),
      <strong>{counts[RESULT_BREAKS]}</strong> break a named rule
      ({pct[RESULT_BREAKS]:.1f}%), and <strong>{counts[RESULT_EDGE]}</strong> raise
      an edge case the rules do not settle ({pct[RESULT_EDGE]:.1f}%). Every result
      records rules version <code>{version}</code>.
    </p>
    <figure id="nftr-catalog-reading-figure">
      <img src="{figure}"
           alt="Counts by result and by rule across the {population} live standard names.">
      <figcaption>
        Left: the three results, on a log scale so the {counts[RESULT_EDGE]}
        edge cases are visible beside the two larger groups. Right: the names
        each rule breaks, and the cases it leaves open. Drawn by
        <code>docs/figures/names-follow-the-rules/nftr-catalog-reading/catalog-reading.py</code>
        from this fragment's own JSON.
      </figcaption>
    </figure>
    <table id="nftr-catalog-reading-by-rule">
      <thead><tr><th>Rule</th><th>Title</th><th>Breaks</th><th>Edge cases</th></tr></thead>
      <tbody>
{rule_rows}
      </tbody>
    </table>
    <p id="nftr-catalog-reading-rule-note">
      A name is counted under each rule that fired on it, so the by-rule breaks
      can sum above the {counts[RESULT_BREAKS]} names that break a rule.
      <code>NR-4</code> and <code>NR-7</code> find nothing live: no live name is
      carried by a parent while no live child carries its words, and the
      duplicate pairs among the incumbents have already been retired from the
      catalog.
    </p>
  </section>

  <section id="nftr-catalog-reading-controls">
    <h2>Controls</h2>
    <table id="nftr-catalog-reading-control-table">
      <thead><tr><th>Set</th><th>Flagged</th><th>Requirement</th><th></th></tr></thead>
      <tbody>
{control_rows}
      </tbody>
    </table>
    <p id="nftr-catalog-reading-control-note">
      The 17 real defects and 13 not-defects come from
      <code>incumbent-failures-under-codified-rules.json</code>. The reader was
      calibrated on them before the catalog was read.
    </p>
    <table id="nftr-catalog-reading-borderline">
      <thead><tr><th>Borderline incumbent</th><th>Reader</th><th>Rule</th><th>Live</th></tr></thead>
      <tbody>
{borderline_rows}
      </tbody>
    </table>
  </section>

  <section id="nftr-catalog-reading-hand-sample">
    <h2>Blind hand read by the coordinating session</h2>
    <p id="nftr-catalog-reading-hand-sample-prose">
      {sample["size"]} names drawn by seed <code>{sample["seed"]}</code> from the
      {population} live names and read by <strong>the coordinating session</strong>
      before it opened any reader verdict. That read is committed at
      <code>{source.get("path", "")}</code>
      (commit <code>{source.get("commit", "")}</code>), and its agreement with
      the reader is recorded beside it. The hand read and the reader agree on
      <strong>{sample["agreement"]} of {sample["total"]}</strong>
      ({100 * sample["agreement"] / sample["total"]:.0f}%), Wilson 95% interval
      [{sample["wilson_95"][0]:.3f}, {sample["wilson_95"][1]:.3f}].{worker_line}
    </p>
    <table id="nftr-catalog-reading-disagreements">
      <thead><tr><th>Name</th><th>Coordinator</th><th>Coordinator's rule</th>
      <th>The coordinator's reason</th><th>Reader</th><th>Reader's rules</th></tr></thead>
      <tbody>
{diff_rows}
      </tbody>
    </table>
    <p id="nftr-catalog-reading-disagreement-note">
      The reader was not changed to raise this agreement; whether it should be
      tightened is the lead's decision. The open rules question the coordinator
      raised about the extra reader findings is
      {html.escape(str(recorded.get("note_on_reader_extra") or "not recorded"))}
    </p>
  </section>

  <section id="nftr-catalog-reading-edge-cases">
    <h2>Edge cases for the lead</h2>
    <p id="nftr-catalog-reading-edge-prose">
      A case the rules do not settle is listed here and never decided by the
      reader. Each is reported as an edge case, not as a break.
    </p>
    <table id="nftr-catalog-reading-edge-table">
      <thead><tr><th>Name</th><th>Rule</th><th>Why it is open</th></tr></thead>
      <tbody>
{_edge_rows(document)}
      </tbody>
    </table>
  </section>

  <section id="nftr-catalog-reading-breaks">
    <h2>Names that break a rule</h2>
    <table id="nftr-catalog-reading-break-table">
      <thead><tr><th>Name</th><th>Rules</th><th>The definition's own words</th></tr></thead>
      <tbody>
{_break_rows(document)}
      </tbody>
    </table>
  </section>

  <section id="nftr-catalog-reading-code">
    <h2>Where the reader lives</h2>
    <p id="nftr-catalog-reading-code-prose">
      The seven rules are checks in the existing audit family,
      <code>audits.run_audits</code>, and the whole-catalog read is
      <code>read_live_names_against_rules</code> over
      <code>LIVE_NAME_STAGES</code>. Each result is one of
      <code>conforms</code>, <code>breaks_a_rule</code> or
      <code>edge_case</code>, and records the rules version it was read at, so a
      ruling that raises the version re-reads the names it affects. The reader
      is calibrated against the controls and scored against the blind sample in
      <code>tests/standard_names/test_naming_rule_reading.py</code>.
    </p>
  </section>

{_suite_html(document)}</article>
"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, help="live-name snapshot as JSON lines")
    parser.add_argument(
        "--hand", type=Path, help="the coordinating session's blind hand read"
    )
    parser.add_argument("--hand-commit", default="", help="commit holding --hand")
    parser.add_argument(
        "--agreement", type=Path, help="the coordinator's recorded agreement"
    )
    parser.add_argument(
        "--agreement-commit", default="", help="commit holding --agreement"
    )
    parser.add_argument(
        "--worker-read", type=Path, help="the worker's own read, kept apart"
    )
    parser.add_argument(
        "--suite", type=Path, help="the two suite arms as {base, head} records"
    )
    parser.add_argument("--json", type=Path, help="write the report here")
    parser.add_argument("--html", type=Path, help="write the fragment here")
    parser.add_argument("--check", type=Path, help="re-derive a committed report")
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
            f"{document['counts_by_result'][RESULT_EDGE]} edge cases, "
            f"hand agreement {document['hand_sample']['agreement']}/"
            f"{document['hand_sample']['total']}"
        )
        return 0

    rows = load_rows(args.rows) if args.rows else pull_rows()
    if not args.hand:
        raise SystemExit("--hand is required when generating a report")
    hand_bytes = args.hand.read_bytes()
    hand_doc = json.loads(hand_bytes)
    if "rows" not in hand_doc or "reader" not in hand_doc:
        raise SystemExit(
            "--hand must be the coordinating session's blind hand read: a "
            "document with a reader and a rows array"
        )
    drawn = draw([str(row["sn_id"]) for row in rows])
    hand = {
        row["name"]: {
            "verdict": row["hand"],
            "rule": row.get("hand_rule"),
            "reason": row.get("reason"),
        }
        for row in hand_doc["rows"]
    }
    missing = sorted(set(drawn) - set(hand))
    extra = sorted(set(hand) - set(drawn))
    if missing or extra:
        raise SystemExit(
            "the drawn sample is not the one the hand read covers: "
            f"{len(missing)} missing, {len(extra)} extra, e.g. {(missing + extra)[:3]}"
        )
    hand_read = {
        "reader": hand_doc["reader"],
        "path": "docs/evidence/fragments/names-follow-the-rules/"
        "catalog-reading-coordinator-hand-read.json",
        "commit": args.hand_commit,
        "sha256": hashlib.sha256(hand_bytes).hexdigest(),
    }
    if args.agreement:
        agreement_bytes = args.agreement.read_bytes()
        agreement = json.loads(agreement_bytes)
        hand_read["recorded_agreement"] = {
            "path": "docs/evidence/fragments/names-follow-the-rules/"
            "catalog-reading-coordinator-agreement.json",
            "commit": args.agreement_commit,
            "sha256": hashlib.sha256(agreement_bytes).hexdigest(),
            "agreement": agreement["agreement"],
            "total": agreement["total"],
            "wilson_95": agreement["wilson_95"],
            "disagreement_count": len(agreement["disagreements"]),
            "note_on_reader_extra": agreement.get("note_on_reader_extra"),
        }
    worker_verdicts = None
    if args.worker_read:
        worker_all = json.loads(args.worker_read.read_text(encoding="utf-8"))[
            "verdicts"
        ]
        worker_verdicts = {
            name: worker_all[name]["result"] for name in drawn if name in worker_all
        }
    document = build(
        rows,
        drawn,
        hand,
        rules_version(),
        hand_read=hand_read,
        worker_verdicts=worker_verdicts,
        suite=json.loads(args.suite.read_text(encoding="utf-8"))
        if args.suite
        else None,
    )

    problems = check(document)
    if problems:
        for problem in problems:
            print(f"FAILED: {problem}")
        return 1

    if args.json:
        args.json.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {args.json}")
    if args.html:
        args.html.write_text(render_html(document), encoding="utf-8")
        print(f"wrote {args.html}")
    if not args.json and not args.html:
        print(json.dumps(document["counts_by_result"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
