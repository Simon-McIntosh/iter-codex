"""Read every live standard name with a model against the naming rules.

The evidence driver for the model reading. It reads every live standard name
with the model seat registered for this stage, over the record each name
carries (unit, definition, documentation and DD source descriptions), keeps
the string reader as a pre-filter whose exact findings stand when the model
does not see them, and scores the reader against the 33 held-out incumbents and
against a blind 100-name sample the coordinating session reads by hand before
the reader opens a verdict on it.

The sample is drawn by a seed neither earlier hand read used, and this driver
draws it first, publishing only names and their catalog text:

    uv run python docs/evidence/fragments/names-follow-the-rules/catalog-model-reading.py \
        --rows live-names.jsonl --seed 20261202 \
        --draw catalog-model-reading-sample.json

The coordinating session reads that file by hand and commits its read, then:

    uv run python docs/evidence/fragments/names-follow-the-rules/catalog-model-reading.py \
        --rows live-names.jsonl --seed 20261202 \
        --hand catalog-model-reading-hand-read.json --hand-commit <sha> \
        --json catalog-model-reading.json --html catalog-model-reading.html

    # re-derive every count from the report and refuse on a mismatch
    uv run python docs/evidence/fragments/names-follow-the-rules/catalog-model-reading.py \
        --check catalog-model-reading.json

``--rows`` is the snapshot written to the reader's run directory rather than
the repository, because it carries every definition at full length.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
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
    read_name_against_rules,
)
from iter_codex.standard_names.name_reading import (  # noqa: E402
    build_model_read,
    rules_version,
)

SEED = 20261202
SAMPLE_SIZE = 100
#: The bar the lead's 2026-12-03 ruling sets for a further tuning round: a
#: reader measured at or above it is tuned again, one below it is recorded as
#: measured and used under per-name review instead.
TUNING_BAR = 90
#: The samples earlier rounds produced, so the page reports all three beside
#: the measurement rather than only the one this run scored. Their figures are
#: the record's, not re-measured: the first was inspected before commit
#: a07d8e7f9 and is diagnostic only, and the second is the lead's reading
#: against the first-round reader, whose files this round does not re-open.
EARLIER_SAMPLES = (
    {
        "seed": 20261202,
        "agreement": 90,
        "total": 100,
        "role": "diagnostic only",
        "note": (
            "inspected before commit a07d8e7f9, whose message states that no "
            "comparison had been made, so it is not a measure on unseen names"
        ),
    },
    {
        "seed": 20261203,
        "agreement": 80,
        "total": 100,
        "role": "first-round reader",
        "note": (
            "the lead's record, read before this round tightened the reader; "
            "that sample and its comparison are not re-opened here"
        ),
    },
)
CEILING_USD = 10.0
FRAGMENTS = REPO_ROOT / "docs/evidence/fragments"
PACKET = FRAGMENTS / "sn-case-file-generation/benchmark-second-round-packet.jsonl"
INCUMBENTS = (
    FRAGMENTS / "sn-case-file-generation/incumbent-failures-under-codified-rules.json"
)
PRIOR_READING = FRAGMENTS / "names-follow-the-rules/catalog-rereading.json"
PRIOR_DRIVER = FRAGMENTS / "names-follow-the-rules/catalog-rereading.py"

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
    "deuterium_tritium_density",
    "deuterium_tritium_density_at_limiter",
    "minor_angle_of_pellet_injector",
)

# The rulings of 2026-12-02 postdate the hand read's draw; the sample rows
# whose verdict they bear on are named in that read's epoch note.
EPOCH_AFFECTED = (
    "deuterium_tritium_density_at_limiter",
    "toroidal_deuterium_tritium_velocity_at_plasma_boundary",
)

RULED_CONFORMING = (
    "gas_flow_due_to_pumping",
    "total_gas_flow_due_to_pumping",
    "gas_flow_of_valve",
    "accumulated_deuterium_equivalent_electron_count_due_to_gas_injection",
)


def _helpers():
    """The earlier reading's helpers: its draw, its interval and its tables."""
    spec = importlib.util.spec_from_file_location("nftr_rereading", PRIOR_DRIVER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


HELPERS = _helpers()


def load_rows(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def load_packet() -> dict[str, dict]:
    return {
        row["name"]: row
        for row in (
            json.loads(line)
            for line in PACKET.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }


def row_from_packet(name: str, packet: dict[str, dict]) -> dict:
    source = packet[name]
    return {
        "sn_id": name,
        "description": source.get("definition") or "",
        "documentation": source.get("documentation") or "",
        "unit": source.get("unit"),
        "source_descriptions": list(source.get("source_descriptions") or ()),
    }


def read_extra(name: str, packet: dict[str, dict], existing: set[str], version: str):
    """Read a control or ruled name that is not in the live population."""
    row = row_from_packet(name, packet)
    prior = read_name_against_rules(
        name,
        description=row["description"],
        documentation=row["documentation"],
        unit=row["unit"],
        source_descriptions=row["source_descriptions"],
        existing_names=sorted(existing),
        rules_version=version,
    )
    from iter_codex.standard_names.name_reading import read_name_with_model

    return read_name_with_model(row, prior, rules_version_value=version)


# The every-name census carries each verdict, rule and words in full, and an
# excerpt of its reasoning: the whole reasoning is kept for every breaking and
# edge-case name, and holding it twice for all 3,149 names puts the report over
# the size a repository commit accepts.
EVERY_NAME_EVIDENCE_CHARS = 240


def state_view(state, *, excerpt: bool = False) -> dict:
    rules = [state.rule] if state.rule else []
    evidence = state.evidence
    if excerpt and len(evidence) > EVERY_NAME_EVIDENCE_CHARS:
        evidence = evidence[: EVERY_NAME_EVIDENCE_CHARS - 1].rstrip() + "…"
    return {
        "name": state.sn_id,
        "result": state.result,
        "rule": state.rule,
        "rules": rules,
        "words": list(state.words),
        "evidence": evidence,
    }


def control_rows(
    by_name: dict, packet: dict[str, dict], existing: set[str], version: str
) -> list[dict]:
    case = json.loads(INCUMBENTS.read_text(encoding="utf-8"))
    out: list[dict] = []
    pairs = (
        (RESULT_BREAKS, "real_defects"),
        (RESULT_CONFORMS, "not_defects_under_the_rules"),
    )
    for expected, key in pairs:
        for entry in case[key]:
            name = entry["member"]
            state = by_name.get(name)
            if state is None:
                read = read_extra(name, packet, existing, version)
                verdict = read.result
                rules = [read.rule] if read.rule else []
                live = False
            else:
                verdict = state.result
                rules = [state.rule] if state.rule else []
                live = True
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


def ruled_rows(
    by_name: dict, packet: dict[str, dict], existing: set[str], version: str
) -> list[dict]:
    out: list[dict] = []
    pairs = (
        (RESULT_BREAKS, RULED_BREAKING),
        (RESULT_CONFORMS, RULED_CONFORMING),
    )
    for expected, names in pairs:
        for name in names:
            state = by_name.get(name)
            if state is None:
                read = read_extra(name, packet, existing, version)
                verdict = read.result
                rules = [read.rule] if read.rule else []
                live = False
            else:
                verdict = state.result
                rules = [state.rule] if state.rule else []
                live = True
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


def hand_verdict(row: dict) -> str:
    return str(row.get("hand") or row.get("verdict") or row.get("coordinator") or "")


def hand_rule(row: dict) -> str | None:
    value = row.get("hand_rule") or row.get("rule")
    return str(value) if value else None


def hand_reason(row: dict) -> str | None:
    value = row.get("reason") or row.get("coordinator_reason")
    return str(value) if value else None


IONS_AND_NEUTRALS = re.compile(
    r"\bions? (?:and|or|plus) neutrals?\b|\bneutrals? (?:and|or|plus) ions?\b", re.I
)


def species_clause(rows: list[dict], states) -> dict:
    """The names that count ions and neutrals together, and whether any breaks.

    The species ruling leaves a name conforming when its definition counts the
    whole species, and a break when a bare species name counts something the
    definition counts over both charge classes is a reading of that ruling.
    """
    by_name = {state.sn_id: state for state in states}
    counted: list[str] = []
    flagged: list[str] = []
    for row in rows:
        if not IONS_AND_NEUTRALS.search(str(row.get("description") or "")):
            continue
        name = str(row["sn_id"])
        counted.append(name)
        state = by_name.get(name)
        if state is not None and state.result == RESULT_BREAKS and state.rule == "NR-1":
            flagged.append(name)
    return {
        "names_counting_ions_and_neutrals": sorted(counted),
        "flagged_under_a_naming_rule": sorted(flagged),
    }


def build(
    rows: list[dict],
    seed: int,
    hand: dict[str, dict] | None,
    hand_read: dict | None,
    suite: dict | None,
    workers: int = 16,
    checkpoint: Path | None = None,
) -> dict:
    version = rules_version()
    result = build_model_read(
        rows, rules_version_value=version, workers=workers, checkpoint=checkpoint
    )
    population = sorted(str(row["sn_id"]) for row in rows)
    by_name = {state.sn_id: state for state in result.states}
    # The sample scored is the committed hand read's own rows. A hand read is
    # drawn and committed before the reader sees the names, so re-drawing it
    # from the seed would score a different set than the one that was read:
    # the committed sample here shares two names with this driver's own draw at
    # its seed. The seeded draw is still reported, as the overlap.
    seed_draw = HELPERS.draw_names(population, seed, SAMPLE_SIZE) if hand else []
    if hand:
        drawn = sorted(hand)
        outside = [name for name in drawn if name not in by_name]
        if outside:
            raise SystemExit(
                f"the hand read names {len(outside)} names outside the live "
                f"population: {outside[:5]}"
            )
        if len(drawn) != SAMPLE_SIZE:
            raise SystemExit(
                f"the hand read carries {len(drawn)} names, not the "
                f"{SAMPLE_SIZE} a sample holds"
            )
    else:
        drawn = []

    sample_rows: list[dict] = []
    agree = 0
    if hand:
        missing = [name for name in drawn if name not in hand]
        if missing:
            raise SystemExit(
                f"the hand read misses {len(missing)} drawn names: {missing[:5]}"
            )
        for name in sorted(drawn):
            hand_row = hand[name]
            state = by_name[name]
            same = hand_verdict(hand_row) == state.result
            agree += 1 if same else 0
            sample_rows.append(
                {
                    "name": name,
                    "coordinator": hand_verdict(hand_row),
                    "coordinator_rule": hand_rule(hand_row),
                    "coordinator_reason": hand_reason(hand_row),
                    "reader": state.result,
                    "reader_rules": [state.rule] if state.rule else [],
                    "reader_words": list(state.words),
                    "reader_evidence": state.evidence,
                    "agree": same,
                }
            )

    packet = load_packet()
    existing = set(population) | set(packet)
    controls = control_rows(by_name, packet, existing, version)
    ruled = ruled_rows(by_name, packet, existing, version)

    previous_version = None
    if PRIOR_READING.exists():
        prior_document = json.loads(PRIOR_READING.read_text(encoding="utf-8"))
        previous_version = prior_document.get("rules_version")

    return {
        "node": "nftr-catalog-model-reading",
        "reader": "string rules pre-filter plus a model read of every name",
        "rules_version": version,
        "seed": seed,
        "population": {
            "live_names": result.live_names,
            "digest_sha256": hashlib.sha256(
                ("\n".join(population)).encode()
            ).hexdigest(),
            "source": "StandardName.name_stage in accepted/reviewed/drafted/pending",
        },
        "rulings": HELPERS.rulings(),
        "species_clause": species_clause(rows, result.states),
        "counts_by_result": result.counts_by_result(),
        "counts_by_rule": result.counts_by_rule(),
        "rules": [{"id": rule, "title": RULE_TITLES[rule]} for rule in NAMING_RULES],
        "breaks": [state_view(state) for state in result.breaking],
        "edge_cases": [state_view(state) for state in result.edge_cases],
        "every_name": [state_view(state, excerpt=True) for state in result.states],
        "controls": controls,
        "ruled_verdicts": ruled,
        "hand_sample": (
            {
                "seed": seed,
                "size": len(drawn),
                "drawn_previous_seed": 20261130,
                "drawn_by": "the committed hand read's own rows",
                "seed_draw_overlap": len(set(drawn) & set(seed_draw)),
                "drawn_sha256": hashlib.sha256(
                    ("\n".join(sorted(drawn))).encode()
                ).hexdigest(),
                "read_before_reader": True,
                "read_by": (hand_read or {}).get("reader"),
                "hand_commit": (hand_read or {}).get("commit"),
                "drawn_previous_version": previous_version,
                "agreement": agree,
                "total": len(drawn),
                "agreement_fraction": round(agree / len(drawn), 4) if drawn else 0.0,
                "wilson_95": HELPERS.wilson(agree, len(drawn)) if drawn else [0.0, 0.0],
                "epoch": {
                    "hand_rules_version": (hand_read or {}).get("rules_version"),
                    "reader_rules_version": version,
                    "rulings_after_the_draw": [
                        entry
                        for entry in HELPERS.rulings()
                        if entry.get("date") == "2026-12-02"
                    ],
                    "sample_names_re_read": [
                        name for name in EPOCH_AFFECTED if name in set(drawn)
                    ],
                },
                "rows": sample_rows,
            }
            if hand
            else None
        ),
        "record_correction": {
            "sample_seed": 20261202,
            "state": "diagnostic_only",
            "statement": (
                "The seed-20261202 hand sample was inspected before commit "
                "a07d8e7f9, whose message said no comparison had been made. "
                "Its reported 90 of 100 agreement is therefore not a measure of "
                "the reader on unseen names and is reported as diagnostic only. "
                "The seed-20261203 sample is the lead's reading of the "
                "first-round reader; this round does not re-open it. The "
                "measure is the seed-20261204 sample."
            ),
        },
        "blind_samples": [
            {
                **entry,
                "wilson_95": HELPERS.wilson(entry["agreement"], entry["total"]),
            }
            for entry in EARLIER_SAMPLES
        ]
        + (
            [
                {
                    "seed": seed,
                    "agreement": agree,
                    "total": len(drawn),
                    "role": "the measure",
                    "note": (
                        "drawn and read blind by the coordinator, then scored "
                        "here against the rules 3.3 reader without changing it"
                    ),
                    "wilson_95": HELPERS.wilson(agree, len(drawn)),
                }
            ]
            if hand
            else []
        ),
        "tuning_bar": {
            "agreement": TUNING_BAR,
            "total": 100,
            "basis": (
                "the lead's 2026-12-03 ruling: a reader below the bar is "
                "recorded as measured rather than tuned further, and repair "
                "uses it with the string reader under per-name review"
            ),
            "met": agree >= TUNING_BAR if hand else None,
        },
        "epoch": {
            "hand_rules_version": (hand_read or {}).get("rules_version"),
            "reader_rules_version": version,
            "rulings_after_the_draw": [
                entry
                for entry in HELPERS.rulings()
                if entry.get("date") == "2026-12-02"
            ],
            "sample_names_re_read": [
                name for name in EPOCH_AFFECTED if name in set(drawn)
            ],
        },
        "previous": {
            "source": "catalog-rereading.json",
            "rules_version": previous_version,
        },
        "suite": suite,
        "spend": {
            "usd": round(result.usd, 4),
            "ceiling_usd": CEILING_USD,
            "basis": "every live name read once by the local model seat at "
            "temperature 0, plus the packet-only controls and ruled names",
        },
        "graph_write": False,
    }


def check(document: dict) -> list[str]:
    """Re-derive every count from the report and return the failures."""
    problems: list[str] = []
    states = document.get("every_name") or []
    names = [state["name"] for state in states]
    if len(names) != len(set(names)):
        problems.append("a name appears more than once in every_name")
    if len(states) != document["population"]["live_names"]:
        problems.append("every_name does not hold the stated live population")
    breaks = document.get("breaks") or []
    edges = document.get("edge_cases") or []
    counts = document.get("counts_by_result") or {}
    if counts.get(RESULT_BREAKS) != len(breaks):
        problems.append("the breaking count does not match the breaking list")
    if counts.get(RESULT_EDGE) != len(edges):
        problems.append("the edge count does not match the edge list")
    if counts.get(RESULT_CONFORMS, 0) + len(breaks) + len(edges) != len(states):
        problems.append("the result counts do not sum to the population")
    for state in breaks:
        if not state.get("rule") or not state.get("words"):
            problems.append(
                f"a breaking name carries no rule or words: {state.get('name')}"
            )
    sample = document.get("hand_sample") or {}
    rows = sample.get("rows") or []
    if sample:
        if len(rows) != sample.get("size"):
            problems.append("the hand sample rows do not match its size")
        if sum(1 for row in rows if row.get("agree")) != sample.get("agreement"):
            problems.append("the agreement count does not match the sample rows")
        total = sample.get("total") or 1
        if sample.get("agreement_fraction") != round(
            sample.get("agreement", 0) / total, 4
        ):
            problems.append("the agreement fraction does not match the counts")
        expected_interval = HELPERS.wilson(sample.get("agreement", 0), total)
        if sample.get("wilson_95") and sample.get("wilson_95") != expected_interval:
            problems.append("the Wilson interval does not re-derive")
    samples = document.get("blind_samples") or []
    if sample:
        if not samples:
            problems.append("the measured sample is absent from blind_samples")
        else:
            measure = samples[-1]
            if measure.get("seed") != sample.get("seed"):
                problems.append("blind_samples does not end with the measured sample")
            if measure.get("agreement") != sample.get("agreement"):
                problems.append(
                    "the measured sample's agreement differs between the "
                    "hand_sample and blind_samples"
                )
            for entry in samples:
                if entry.get("wilson_95") != HELPERS.wilson(
                    entry.get("agreement", 0), entry.get("total") or 1
                ):
                    problems.append(
                        f"the interval for seed {entry.get('seed')} does not re-derive"
                    )
            bar = document.get("tuning_bar") or {}
            if bar.get("met") != (
                sample.get("agreement", 0)
                >= (document.get("tuning_bar") or {}).get("agreement", 0)
            ):
                problems.append("the tuning bar verdict does not re-derive")
    controls = document.get("controls") or []
    real = [item for item in controls if item["expected"] == RESULT_BREAKS]
    hits = sum(1 for item in real if item["met"])
    false_flags = sum(
        1
        for item in controls
        if item["expected"] == RESULT_CONFORMS and item["reader"] == RESULT_BREAKS
    )
    if len(real) != 17:
        problems.append(f"the controls carry {len(real)} real defects, not 17")
    if hits < 16:
        problems.append(f"the reader flags only {hits} of {len(real)} real defects")
    if false_flags:
        problems.append(f"the reader flags {false_flags} not-defects")
    unmet = [
        item["name"]
        for item in document.get("ruled_verdicts") or []
        if not item.get("met")
    ]
    if unmet:
        problems.append(f"the ruled names miss their ruled verdict: {unmet}")
    clause = document.get("species_clause") or {}
    if clause.get("flagged_under_a_naming_rule"):
        problems.append(
            "the reader flags names that count ions and neutrals together: "
            + ", ".join(clause["flagged_under_a_naming_rule"])
        )
    if document.get("graph_write"):
        problems.append("the report claims a graph write")
    correction = document.get("record_correction") or {}
    if correction.get("state") != "diagnostic_only":
        problems.append("the report does not correct the earlier sample record")
    if correction and "a07d8e7f9" not in str(correction.get("statement") or ""):
        problems.append("the record correction does not name the commit")
    return problems


def epoch_paragraph(document: dict) -> str:
    """Say which rulings postdate the draw and which sample rows they touch."""
    sample = document.get("hand_sample") or {}
    epoch = sample.get("epoch") or {}
    names = epoch.get("sample_names_re_read") or []
    if not names:
        return ""
    return (
        "    <p>Two lead rulings of "
        f"{epoch.get('rulings_after_the_draw')[0].get('date')} postdate the "
        "draw. They raised the rules file to version "
        f"<code>{document['rules_version']} </code>and every name was read "
        "against it; the sample rows whose verdict they bear on were read "
        "again at the new version: "
        + ", ".join(f"<code>{name}</code>" for name in names)
        + ".</p>"
    )


def _words(item: dict) -> str:
    return "; ".join(f"\u201c{word}\u201d" for word in item.get("words") or ()) or "--"


def render_html(document: dict) -> str:
    esc = HELPERS._esc
    row = HELPERS._row
    table = HELPERS._table
    counts = document["counts_by_result"]
    population = document["population"]["live_names"]
    sample = document.get("hand_sample")
    version = document["rules_version"]
    parts: list[str] = []

    parts.append(
        '<article class="evidence-fragment" id="nftr-catalog-model-reading">\n'
        "  <header>\n"
        '    <h1 id="nftr-catalog-model-reading-title">A model reads every live '
        "name against its own definition</h1>\n"
        '    <p id="nftr-catalog-model-reading-meta">Node '
        f"<code>{esc(document['node'])}</code> \u00b7 plan "
        "<code>names-follow-the-rules</code> \u00a75 \u00b7 rules file at "
        f"version <code>{esc(version)}</code> \u00b7 {population} live names "
        "read with their unit, definition, documentation and DD source "
        f"descriptions \u00b7 "
        + (f"hand sample seed {sample['seed']} (diagnostic)" if sample else "")
        + f"spend "
        f"USD {document['spend']['usd']:.2f} of a USD "
        f"{document['spend']['ceiling_usd']:.0f} ceiling \u00b7 no graph "
        "write.</p>\n"
        "  </header>\n"
    )

    titles = {item["id"]: item["title"] for item in document["rules"]}
    rule_rows = [
        row(
            [
                rule,
                esc(titles.get(rule, "")),
                str(tally["breaking"]),
                str(tally["edge_case"]),
            ]
        )
        for rule, tally in document["counts_by_rule"].items()
    ]
    parts.append(
        '  <section id="nftr-catalog-model-reading-result">\n'
        "    <h2>Result</h2>\n"
        f"    <p>{counts[RESULT_CONFORMS]} names conform, "
        f"{counts[RESULT_BREAKS]} break a rule and {counts[RESULT_EDGE]} are "
        "edge cases. A rule's tally counts the names whose single verdict "
        "carries that rule, so the two columns are disjoint and their sum is "
        "the number of names that break a rule or stand open.</p>\n"
        '    <figure id="nftr-catalog-model-reading-figure">\n'
        '      <img src="/imas-codex/figures/names-follow-the-rules/'
        'names-follow-the-rules-s5/model-reading.svg" alt="The reader\'s share correct '
        "on the blind hand sample and on each held-out control set, with Wilson "
        '95% intervals.">\n'
        "      <figcaption>\n"
        "        The reader's score on each set it was measured against, as a "
        "share correct: "
        + ("agreement with the blind hand read, " if sample else "")
        + "the real defects "
        "flagged, the narrowed cases it leaves unflagged, and the names carrying "
        "a lead ruling given that verdict. The line is Wilson's 95% interval on "
        "that set's own size. Drawn by\n"
        "        <code>docs/figures/names-follow-the-rules/"
        "names-follow-the-rules-s5/model-reading.py</code> from this fragment's own "
        "JSON.\n"
        "      </figcaption>\n"
        "    </figure>\n"
        + table(
            ["Rule", "Title", "Breaking", "Edge case"],
            rule_rows,
            "nftr-catalog-model-reading-rules-table",
        )
        + "  </section>\n"
    )

    break_rows = [
        row(
            [
                f"<code>{esc(item['name'])}</code>",
                esc(item.get("rule") or "--"),
                esc(item.get("evidence") or "--"),
                esc(_words(item)),
            ]
        )
        for item in document["breaks"]
    ]
    parts.append(
        '  <section id="nftr-catalog-model-reading-breaks">\n'
        "    <h2>The names read as breaking a rule</h2>\n"
        f"    <p>{len(document['breaks'])} live names, each with the rule, the "
        "reading and the words the reading rests on. The words are copied from "
        "the name, unit, definition, documentation or DD source descriptions, "
        "and a reading whose quotes are not found in the record is discarded.</p>\n"
        + table(
            ["Name", "Rule", "Why", "Words"],
            break_rows,
            "nftr-catalog-model-reading-breaks-table",
        )
        + "  </section>\n"
    )

    edge_rows = [
        row(
            [
                f"<code>{esc(item['name'])}</code>",
                esc(item.get("rule") or "--"),
                esc(item.get("evidence") or "--"),
            ]
        )
        for item in document["edge_cases"]
    ]
    parts.append(
        '  <section id="nftr-catalog-model-reading-edges">\n'
        "    <h2>The cases the rules leave open</h2>\n"
        "    <p>Each is a case the rules file names and does not decide, so the "
        "reader neither conforms nor breaks it.</p>\n"
        + table(
            ["Name", "Rule", "Reading"],
            edge_rows,
            "nftr-catalog-model-reading-edges-table",
        )
        + "  </section>\n"
    )

    correction = document.get("record_correction") or {}
    if correction:
        parts.append(
            '  <section id="nftr-catalog-model-reading-correction">\n'
            "    <h2>A corrected record</h2>\n"
            f"    <p>{esc(correction.get('statement') or '')}</p>\n"
            "  </section>\n"
        )

    samples = document.get("blind_samples") or []
    bar = document.get("tuning_bar") or {}
    if samples:
        sample_table = [
            row(
                [
                    str(item["seed"]),
                    f"{item['agreement']} of {item['total']}",
                    f"[{item['wilson_95'][0]:.3f}, {item['wilson_95'][1]:.3f}]",
                    esc(item.get("role") or "--"),
                    esc(item.get("note") or "--"),
                ]
            )
            for item in samples
        ]
        measure = samples[-1]
        if bar.get("met") is False:
            reading = (
                f"At {measure['agreement']} of {measure['total']} the reader is "
                f"below the bar of {bar['agreement']} the lead's ruling sets for "
                "another tuning round, so it is recorded as measured and not "
                "tuned further. Repair uses it together with the string reader "
                "under per-name review."
            )
        else:
            reading = (
                f"At {measure['agreement']} of {measure['total']} the reader is "
                f"at or above the bar of {bar['agreement']}, so a further "
                "tuning round is the ruling's call rather than this report's."
            )
        provenance = ""
        if sample:
            provenance = (
                f" The measured sample holds {sample['size']} names read at "
                f"seed {sample['seed']} and committed at "
                f"{esc(sample.get('hand_commit') or 'an unstated revision')}. "
                f"The sample scored is the committed read's own rows; this "
                f"driver's seeded draw at that seed shares "
                f"{sample.get('seed_draw_overlap', 0)} of its names, so a fresh "
                "draw would score a different set. The read declares rules "
                f"version {esc(str((sample.get('epoch') or {}).get('hand_rules_version')))} "
                f"while the reader is at {esc(str(document['rules_version']))}; "
                "the comparison is made against the current reader, as the "
                "ruling directs."
            )
        parts.append(
            '  <section id="nftr-catalog-model-reading-samples">\n'
            "    <h2>The three blind samples</h2>\n"
            "    <p>Each sample is 100 names drawn from the live population and "
            "read blind by the coordinator before the reader saw them.</p>\n"
            f"    <p>{esc(reading)}{provenance}</p>\n"
            + table(
                ["Seed", "Agreement", "Wilson 95%", "Role", "Note"],
                sample_table,
                "nftr-catalog-model-reading-samples-table",
            )
            + "  </section>\n"
        )

    disagreement_rows = [
        row(
            [
                f"<code>{esc(item['name'])}</code>",
                esc(item["coordinator"]),
                esc(item.get("coordinator_rule") or "--"),
                esc(item.get("coordinator_reason") or "--"),
                esc(item["reader"]),
                esc(", ".join(item.get("reader_rules") or []) or "--"),
                esc(item.get("reader_evidence") or "--"),
            ]
        )
        for item in (sample["rows"] if sample else [])
        if not item["agree"]
    ]
    interval = sample["wilson_95"] if sample else (0.0, 0.0)
    if sample:
        parts.append(
            '  <section id="nftr-catalog-model-reading-hand">\n'
            "    <h2>The blind hand read</h2>\n"
            + f"    <p>The reading session agrees with the reader on "
            f"<strong>{sample['agreement']} of {sample['total']}</strong> names "
            f"({100.0 * sample['agreement_fraction']:.0f}%), Wilson 95% interval "
            f"[{interval[0]:.3f}, {interval[1]:.3f}]. The sample is the "
            f"{sample['size']} rows committed at "
            f"{esc(sample.get('hand_commit') or 'an unstated revision')} at seed "
            f"{sample['seed']}, read by the coordinator before any reader verdict "
            "on these names was opened. Every disagreement is listed below with "
            "both verdicts.</p>\n"
            + epoch_paragraph(document)
            + "\n"
            + table(
                [
                    "Name",
                    "Hand read",
                    "Hand rule",
                    "Hand reason",
                    "Reader",
                    "Reader rules",
                    "Reader reading",
                ],
                disagreement_rows,
                "nftr-catalog-model-reading-disagreements-table",
            )
            + "  </section>\n"
        )

    control_rows = [
        row(
            [
                f"<code>{esc(item['name'])}</code>",
                "live" if item["live"] else "retired",
                esc(item["expected"]),
                esc(item["reader"]),
                esc(", ".join(item["reader_rules"]) or "--"),
                "yes" if item["met"] else "NO",
            ]
        )
        for item in document["controls"]
    ]
    real = [item for item in document["controls"] if item["expected"] == RESULT_BREAKS]
    false_flags = [
        item
        for item in document["controls"]
        if item["expected"] == RESULT_CONFORMS and item["reader"] == RESULT_BREAKS
    ]
    parts.append(
        '  <section id="nftr-catalog-model-reading-controls">\n'
        "    <h2>The recorded incumbents</h2>\n"
        f"    <p>The reader flags <strong>{sum(1 for item in real if item['met'])}"
        f" of {len(real)}</strong> recorded real defects and "
        f"<strong>{len(false_flags)}</strong> of the "
        f"{len(document['controls']) - len(real)} narrowed cases the rules do "
        "not treat as defects. The requirement is at least 16 of 17 and none "
        "of the 13.</p>\n"
        + table(
            ["Name", "Catalog", "Recorded", "Reader", "Rules", "Met"],
            control_rows,
            "nftr-catalog-model-reading-controls-table",
        )
        + "  </section>\n"
    )

    ruled_rows = [
        row(
            [
                f"<code>{esc(item['name'])}</code>",
                "live" if item["live"] else "retired",
                esc(item["expected"]),
                esc(item["reader"]),
                esc(", ".join(item["reader_rules"]) or "--"),
                "yes" if item["met"] else "NO",
            ]
        )
        for item in document["ruled_verdicts"]
    ]
    met = sum(1 for item in document["ruled_verdicts"] if item["met"])
    clause = document.get("species_clause") or {}
    clause_count = len(clause.get("names_counting_ions_and_neutrals") or [])
    clause_names = clause.get("flagged_under_a_naming_rule") or []
    parts.append(
        '  <section id="nftr-catalog-model-reading-ruled">\n'
        "    <h2>The ruled cases, read back</h2>\n"
        f"    <p>{met} of {len(document['ruled_verdicts'])} read the verdict "
        "the 2026-11-30 rulings settle. The conforming species side is read as "
        "conforming: a definition that counts equivalent electrons over bare "
        "nuclei does not break the species ruling.</p>\n"
        f"    <p>The charge-class side is measured over the population: "
        f"{clause_count} live names count ions and neutrals together in their "
        f"definition, and {len(clause_names)} of them the reader flags"
        + (
            ": " + ", ".join(f"<code>{esc(name)}</code>" for name in clause_names)
            if clause_names
            else ""
        )
        + ".</p>\n"
        + table(
            ["Name", "Catalog", "Ruled verdict", "Reader", "Rules", "Meets"],
            ruled_rows,
            "nftr-catalog-model-reading-ruled-table",
        )
        + "  </section>\n"
    )

    suite = document.get("suite")
    if suite:
        base, head_arm = suite["base"], suite["head"]
        arm_rows = [
            row(
                [
                    label,
                    esc(arm.get("revision") or "--"),
                    str(arm.get("failure_count", 0)),
                    esc(arm.get("summary", "")),
                ]
            )
            for label, arm in (("base", base), ("head", head_arm))
        ]
        added = suite.get("added_failures") or []
        verdict = (
            f"The head arm adds <strong>{len(added)}</strong> failing tests"
            if added
            else "The head arm adds <strong>no</strong> failing test"
        )
        parts.append(
            '  <section id="nftr-catalog-model-reading-suite">\n'
            "    <h2>Suite, base against head</h2>\n"
            "    <p><code>tests/standard_names</code> is the whole directory, "
            "run as one job on a compute partition. "
            + verdict
            + ".</p>\n"
            + table(
                ["Arm", "Revision", "Failures", "Summary"],
                arm_rows,
                "nftr-catalog-model-reading-suite-table",
            )
            + "  </section>\n"
        )

    parts.append(
        '  <section id="nftr-catalog-model-reading-method">\n'
        "    <h2>Method</h2>\n"
        "    <p>The string rules in the catalog audit run first as a pre-filter, "
        "and their "
        "exact findings stand: a break the string reader proves with a quote "
        "from the record is a break. The model then reads every name with its "
        "unit, definition, documentation and DD source descriptions against "
        "the rules file at one recorded version, and returns one verdict, the "
        "rule it breaks where it breaks one, and the words that show it. A "
        "reading whose quotes are not found verbatim in the record is "
        "discarded and the string finding stands. The rules file's open cases "
        "are listed and not sent to the model. Every live name is read; the "
        "JSON beside this page carries each name's verdict, rule and words. No "
        "graph write is performed.</p>\n"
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
    parser.add_argument("--suite", type=Path, help="the two suite arms")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument(
        "--checkpoint", type=Path, help="JSON-lines file the read resumes from"
    )
    parser.add_argument("--json", type=Path)
    parser.add_argument("--html", type=Path)
    parser.add_argument("--check", type=Path)
    args = parser.parse_args(argv)

    if args.check:
        document = json.loads(args.check.read_text(encoding="utf-8"))
        problems = check(document)
        if problems:
            for problem in problems:
                print(f"FAILED: {problem}")
            return 1
        print(
            f"OK: {document['population']['live_names']} names at rules "
            f"{document['rules_version']}, "
            f"{document['counts_by_result'][RESULT_BREAKS]} breaks, "
            f"{document['counts_by_result'][RESULT_EDGE]} edge cases, "
            + (
                "hand agreement "
                f"{document['hand_sample']['agreement']}/"
                f"{document['hand_sample']['total']}"
                if document.get("hand_sample")
                else "no sample comparison"
            )
        )
        return 0

    if not args.rows:
        raise SystemExit("--rows is required")
    if args.seed in (20261129, 20261130):
        raise SystemExit("the fresh sample needs a seed neither hand read used")
    rows = load_rows(args.rows)
    if len(rows) < SAMPLE_SIZE:
        raise SystemExit(f"--rows holds only {len(rows)} names")

    if args.draw:
        names = HELPERS.draw_names(
            [str(item["sn_id"]) for item in rows], args.seed, SAMPLE_SIZE
        )
        document = HELPERS.sample_document(rows, names, args.seed)
        args.draw.write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8")
        print(f"drew {len(names)} names at seed {args.seed} into {args.draw}")
        return 0

    hand: dict[str, dict] = {}
    hand_doc: dict | None = None
    if args.hand:
        hand_doc = json.loads(args.hand.read_text(encoding="utf-8"))
        hand_rows = hand_doc.get("rows") or []
        if not hand_doc.get("reader") or not hand_rows:
            raise SystemExit("--hand must name the reader and carry a rows array")
        for item in hand_rows:
            verdict = hand_verdict(item)
            if not verdict:
                raise SystemExit(
                    f"the hand read gives no verdict for {item.get('name')}"
                )
            hand[item["name"]] = {
                "verdict": verdict,
                "rule": hand_rule(item),
                "reason": hand_reason(item),
            }
    suite = HELPERS.load_suite(args.suite) if args.suite else None
    document = build(
        rows,
        args.seed,
        hand or None,
        {**(hand_doc or {}), "commit": args.hand_commit} if hand_doc else None,
        suite,
        workers=args.workers,
        checkpoint=args.checkpoint,
    )
    if args.json:
        args.json.write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8")
    if args.html:
        args.html.write_text(render_html(document), encoding="utf-8")
    print(
        f"read {document['population']['live_names']} names at rules "
        f"{document['rules_version']}: "
        f"{document['counts_by_result'][RESULT_BREAKS]} break, "
        f"{document['counts_by_result'][RESULT_EDGE]} edge, "
        + (
            "hand agreement "
            f"{document['hand_sample']['agreement']}/"
            f"{document['hand_sample']['total']}"
            if document.get("hand_sample")
            else "no sample comparison"
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
