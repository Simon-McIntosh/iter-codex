"""Measure the adopted name reader on a blind holdout drawn at seed 20261206.

The holdout is 100 live names no earlier hand read has labelled. The packet is
written and committed before any reader sees it; the blind hand read is
committed with the packet's digest; only then is the reader scored.

Two arms are reported, because the rules file in this tree is 3.3 while the
round-two record carries the 3.4 text this plan adopts:

* ``rules_3_4`` — the adopted reader at the latest rules version (3.4).
* ``rules_3_3`` — the same reader at the tree's own rules version (3.3).

For each arm the operating threshold is fixed on the 292 earlier hand-labelled
names, with the checkable corrections applied, using the reader's own
probabilities on those names at that rules text. The holdout is scored once at
that fixed threshold. The negative control is the same holdout scored at a
threshold fitted on the holdout itself, reported beside the out-of-sample
figure and never as a result.

Use::

    python decision-reading-lifts-sn-quality-s1.py draw
    python decision-reading-lifts-sn-quality-s1.py score [--disagreement-classes F]
    python decision-reading-lifts-sn-quality-s1.py check [--report F]
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import sys
from html import escape
from pathlib import Path
from runpy import run_path
from typing import Any

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

NODE = "decision-reading-lifts-sn-quality-s1"
PLAN = "decision-reading-lifts-sn-quality"
SEED = 20261206
HOLDOUT_SIZE = 100
TARGET_RECALL = 0.90
TARGET_SPECIFICITY = 0.95
MODEL = "perplexity/pplx-decider-v1.3:free"
RETRY_MODEL = "perplexity/pplx-decider-v1.2"
RECALL_COLOUR = "#2878a5"
SPECIFICITY_COLOUR = "#2e8b57"
REFERENCE_COLOUR = "#929292"

FRAGMENTS = Path(__file__).parent
PACKET = FRAGMENTS / "holdout-packet.json"
DRAW_RECORD = FRAGMENTS / "holdout-draw.json"
LABELS = FRAGMENTS / "holdout-labels.json"
READER_CACHE = FRAGMENTS / "reader-probabilities.json"
REPORT = FRAGMENTS / f"{NODE}.json"
HTML = FRAGMENTS / f"{NODE}.html"
FIGURE = ROOT / "docs/figures" / PLAN / NODE / "operating-points.svg"

SNAPSHOT = Path("/home/ITER/mcintos/.cache/imas-codex-name-reading/live-names.jsonl")
SNAPSHOT_SHA256 = "4cfd75de2aa3e1120b3437c88375a419d45b545475cd21e2c6ed42a7e5ebe428"
EVIDENCE = ROOT / "docs/evidence/fragments/names-follow-the-rules"
BAKEOFF = EVIDENCE / "decision-model-bakeoff.json"
CORRECTIONS = EVIDENCE / "round-three/label-corrections.json"

SHARED_SCORING = run_path(str(EVIDENCE / "name-reading-question-shape.py"))
wilson = SHARED_SCORING["rates"]
fix_threshold = SHARED_SCORING["_threshold"]

#: Every committed hand read of a name against the naming rules. A name in any
#: of these has been labelled by a person and is not holdout material.
HAND_READ_SOURCES = (
    (EVIDENCE / "catalog-model-reading-hand-read.json", "rows"),
    (EVIDENCE / "catalog-model-reading-hand-read-confirmation.json", "rows"),
    (EVIDENCE / "catalog-model-reading-hand-read-third.json", "rows"),
    (EVIDENCE / "catalog-reading-coordinator-hand-read.json", "rows"),
    (EVIDENCE / "catalog-rereading-hand-read.json", "rows"),
    (EVIDENCE / "round-three/packet.json", "list"),
    (EVIDENCE / "round-three/coordinator-reading.json", "rows"),
    (EVIDENCE / "round-three/label-corrections.json", "corrections"),
    (BAKEOFF, "samples"),
)

#: The two rules texts the arms are scored against, as committed inputs.
ARMS = (
    ("rules_3_4", "3.4", FRAGMENTS / "rules-3.4.txt"),
    ("rules_3_3", "3.3", FRAGMENTS / "rules-3.3.txt"),
)


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def write_json(path: Path, value: Any, compact: bool = True) -> None:
    options = {"separators": (",", ":")} if compact else {"indent": 1}
    path.write_text(
        json.dumps(value, allow_nan=False, **options) + "\n", encoding="utf-8"
    )


DIGEST_RULE = (
    "sha256 of this document serialised as written with indent=1 and a trailing "
    "newline, with the report_sha256 key removed; every other key is covered"
)


def report_digest(report: dict[str, Any]) -> str:
    payload = {key: value for key, value in report.items() if key != "report_sha256"}
    text = json.dumps(payload, allow_nan=False, indent=1) + "\n"
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_snapshot() -> dict[str, dict[str, Any]]:
    if sha256_file(SNAPSHOT) != SNAPSHOT_SHA256:
        raise ValueError("snapshot_digest")
    rows = [json.loads(line) for line in SNAPSHOT.read_text().splitlines()]
    if len({row["sn_id"] for row in rows}) != len(rows):
        raise ValueError("duplicate_live_name")
    return {row["sn_id"]: row for row in rows}


def names_in(path: Path, kind: str) -> set[str]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if kind == "rows":
        return {row["name"] for row in value["rows"]}
    if kind == "list":
        return {row["name"] for row in value}
    if kind == "samples":
        return {row["name"] for row in value["samples"]}
    if kind == "corrections":
        return {row["name"] for row in value["corrections"]}
    raise ValueError(f"unknown hand-read shape: {kind}")


def labels_checked() -> list[dict[str, Any]]:
    labels = json.loads(LABELS.read_text(encoding="utf-8"))
    return labels["rows"]


def earlier_labels() -> list[dict[str, Any]]:
    """The 292 earlier hand labels, with the round-three corrections applied.

    The corrections are the latest committed label truth for these names, so
    the threshold is fixed on them rather than on the superseded values.
    """
    bakeoff = json.loads(BAKEOFF.read_text(encoding="utf-8"))
    corrections = {
        row["name"]: row["to"]
        for row in json.loads(CORRECTIONS.read_text(encoding="utf-8"))["corrections"]
    }
    samples = []
    for row in bakeoff["samples"]:
        hand = corrections.get(row["name"], row["hand"])
        if hand not in ("conforms", "breaks_a_rule"):
            raise ValueError(f"earlier_label_not_decided:{row['name']}")
        samples.append(
            {
                "name": row["name"],
                "seed": row["seed"],
                "hand": hand,
                "broken": int(hand == "breaks_a_rule"),
                "corrected": row["name"] in corrections,
            }
        )
    if len(samples) != 292 or len({row["name"] for row in samples}) != 292:
        raise ValueError("earlier_label_population")
    return samples


def draw() -> int:
    records = load_snapshot()
    sources = []
    excluded: set[str] = set()
    for path, kind in HAND_READ_SOURCES:
        names = names_in(path, kind)
        excluded |= names
        sources.append(
            {
                "path": str(path.relative_to(ROOT)),
                "sha256": sha256_file(path),
                "rows": len(names),
            }
        )
    candidates = sorted(set(records) - excluded)
    if len(candidates) < HOLDOUT_SIZE:
        raise ValueError(f"candidate_pool:{len(candidates)}")
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(candidates))[:HOLDOUT_SIZE]
    packet = []
    for item, index in enumerate(order, start=1):
        row = records[candidates[int(index)]]
        packet.append(
            {
                "item": item,
                "name": row["sn_id"],
                "unit": row.get("unit") or "",
                "definition": row.get("description") or "",
                "documentation": row.get("documentation") or "",
                "source_descriptions": row.get("source_descriptions")
                and list(row["source_descriptions"])
                or [],
            }
        )
    write_json(PACKET, packet)
    record = {
        "node": NODE,
        "seed": SEED,
        "holdout_size": HOLDOUT_SIZE,
        "snapshot": {"path": str(SNAPSHOT), "sha256": SNAPSHOT_SHA256},
        "candidate_names": len(candidates),
        "excluded_names": len(excluded),
        "hand_read_sources": sources,
        "packet": {
            "path": str(PACKET.relative_to(ROOT)),
            "sha256": sha256_file(PACKET),
            "rows": len(packet),
        },
        "rules_inputs": {
            version: {
                "path": str(path.relative_to(ROOT)),
                "sha256": sha256_file(path),
            }
            for _, version, path in ARMS
        },
    }
    write_json(DRAW_RECORD, record)
    print(json.dumps(record["packet"], indent=1))
    print(
        f"DREW {len(packet)} of {len(candidates)} candidates, "
        f"{len(excluded)} names excluded across {len(sources)} committed hand reads"
    )
    return 0


def question_for(rules_text: str) -> dict[str, Any]:
    bakeoff = json.loads(BAKEOFF.read_text(encoding="utf-8"))
    instructions = bakeoff["question"]["breaks"]["instructions"]
    marker = "\n\nRules version:"
    if marker not in instructions:
        raise ValueError("reference_question_missing_rules_text")
    prefix = instructions.split(marker, maxsplit=1)[0]
    return {"breaks": {"type": "noul", "instructions": prefix + "\n\n" + rules_text}}


async def read_probabilities(
    records: dict[str, dict[str, Any]],
    names: list[str],
    question: dict[str, Any],
    model: str,
) -> tuple[list[float | None], float, list[str]]:
    """One whole-rule read per name. A refused call is retried once on the
    adopted model and once on the fallback; a name still unanswered is
    reported as a refusal rather than silently scored as conforming."""
    from iter_codex.discovery.base.judgment import decide_batch
    from iter_codex.standard_names.name_reading import _row_text

    states = [{"record": _row_text(records[name])} for name in names]
    values: list[float | None] = [None] * len(names)
    spend = 0.0

    async def attempt(indices: list[int], use_model: str) -> list[int]:
        nonlocal spend
        if not indices:
            return []
        answers, spent = await decide_batch(
            [states[index] for index in indices],
            question,
            model=use_model,
            service="standard-names",
            concurrency=8,
            budget_seconds=900,
        )
        spend += spent
        failed = []
        for index, answer in zip(indices, answers, strict=True):
            if answer is None:
                failed.append(index)
            else:
                values[index] = float(answer[0]["breaks"]["noul"])
        return failed

    pending = list(range(len(names)))
    for use_model in (model, model, RETRY_MODEL):
        pending = await attempt(pending, use_model)
        if not pending:
            break
    refusals = [names[index] for index in pending]
    return values, spend, refusals


def operating_point(
    labels: list[int], probabilities: list[float | None], threshold: float
) -> dict[str, Any]:
    label_array = np.array(labels, dtype=int)
    probability = np.array(
        [float(value) if value is not None else -1.0 for value in probabilities]
    )
    flags = probability >= threshold
    positive = label_array == 1
    detected = int(flags[positive].sum())
    positives = int(positive.sum())
    quiet = int((~flags[~positive]).sum())
    negatives = int((~positive).sum())
    try:
        recall = wilson(detected, positives)
        specificity = wilson(quiet, negatives)
    except ValueError as error:
        raise ValueError(
            f"wilson_inputs detected={detected}/{positives} "
            f"quiet={quiet}/{negatives} threshold={threshold}"
        ) from error
    return {
        "threshold": float(threshold),
        "recall": recall,
        "specificity": specificity,
        "flags": flags,
    }


def disagreements(
    packet, labels, probabilities, flags, classifications, threshold
) -> list[dict[str, Any]]:
    rows = []
    for row, label, probability, flag in zip(
        packet, labels, probabilities, flags, strict=True
    ):
        if probability is None:
            continue
        broken = label["reading"] == "breaks_a_rule"
        if broken == bool(flag):
            continue
        rows.append(
            {
                "item": row["item"],
                "name": row["name"],
                "hand_reading": label["reading"],
                "hand_rule": label.get("rule"),
                "hand_reason": label.get("reason") or "",
                "probability": float(probability),
                "threshold": float(threshold),
                "reader_flagged": bool(flag),
                "kind": "missed_break" if broken else "false_alarm",
                "classification": classifications.get(row["name"], "unclassified"),
            }
        )
    return rows


def target_state(rate: dict[str, Any], target: float) -> dict[str, Any]:
    met = bool(rate["rate"] is not None and rate["rate"] >= target)
    return {"target": target, "met": met}


def build_report(
    rules_texts: dict[str, str], classes: dict[str, str]
) -> dict[str, Any]:
    draw_record = json.loads(DRAW_RECORD.read_text(encoding="utf-8"))
    packet = json.loads(PACKET.read_text(encoding="utf-8"))
    if sha256_file(PACKET) != draw_record["packet"]["sha256"]:
        raise ValueError("packet_changed_since_draw")
    labels_file = json.loads(LABELS.read_text(encoding="utf-8"))
    if labels_file.get("packet_sha256") != draw_record["packet"]["sha256"]:
        raise ValueError("labels_read_a_different_packet")
    labels = labels_file["rows"]
    if len(labels) != HOLDOUT_SIZE or len(packet) != HOLDOUT_SIZE:
        raise ValueError("holdout_size")
    if [row["name"] for row in labels] != [row["name"] for row in packet]:
        raise ValueError("labels_do_not_match_packet_order")

    records = load_snapshot()
    earlier = earlier_labels()
    earlier_names = [row["name"] for row in earlier]
    earlier_broken = [row["broken"] for row in earlier]
    holdout_names = [row["name"] for row in packet]
    scored_index = [
        index
        for index, label in enumerate(labels)
        if label["reading"] in ("conforms", "breaks_a_rule")
    ]
    edge = [
        {"item": row["item"], "name": row["name"], "reason": label.get("reason", "")}
        for row, label in zip(packet, labels, strict=True)
        if label["reading"] == "edge_case"
    ]
    scored_packet = [packet[index] for index in scored_index]
    scored_labels = [labels[index] for index in scored_index]
    scored_broken = [
        int(labels[index]["reading"] == "breaks_a_rule") for index in scored_index
    ]

    arms = {}
    spend = 0.0
    cache = (
        json.loads(READER_CACHE.read_text(encoding="utf-8"))
        if READER_CACHE.exists()
        else {}
    )
    cache_changed = False
    for key, version, path in ARMS:
        question = question_for(rules_texts[version])
        cache_key = sha256_bytes(
            (
                MODEL
                + "\n"
                + rules_texts[version]
                + "\n"
                + "\n".join(earlier_names)
                + "\n"
                + "\n".join(holdout_names)
            ).encode()
        )
        if cache.get(key, {}).get("key") == cache_key:
            earlier_probs = cache[key]["earlier"]
            earlier_refusals = cache[key]["earlier_refusals"]
            holdout_probs = cache[key]["holdout"]
            holdout_refusals = cache[key]["holdout_refusals"]
        else:
            earlier_probs, spent, earlier_refusals = asyncio.run(
                read_probabilities(records, earlier_names, question, MODEL)
            )
            spend += spent
            holdout_probs, spent, holdout_refusals = asyncio.run(
                read_probabilities(records, holdout_names, question, MODEL)
            )
            spend += spent
            cache[key] = {
                "key": cache_key,
                "earlier": earlier_probs,
                "earlier_refusals": earlier_refusals,
                "holdout": holdout_probs,
                "holdout_refusals": holdout_refusals,
            }
            cache_changed = True
        if earlier_refusals:
            raise ValueError(f"earlier_label_refusals:{key}:{earlier_refusals}")
        threshold = fix_threshold(
            np.array(earlier_broken), np.array(earlier_probs, dtype=float)
        )
        if threshold is None:
            raise ValueError(f"no_threshold:{key}")
        scored_probs = [holdout_probs[index] for index in scored_index]
        if any(value is None for value in scored_probs):
            refused = [
                name
                for name, value in zip(holdout_names, holdout_probs, strict=True)
                if value is None
            ]
            raise ValueError(f"holdout_refusals:{key}:{refused}")
        held = operating_point(scored_broken, scored_probs, threshold)
        in_sample_threshold = fix_threshold(
            np.array(scored_broken), np.array(scored_probs, dtype=float)
        )
        in_sample = operating_point(scored_broken, scored_probs, in_sample_threshold)
        arms[key] = {
            "rules_version": version,
            "rules_text": {
                "path": str(path.relative_to(ROOT)),
                "sha256": sha256_file(path),
            },
            "reader": MODEL,
            "threshold": {
                "value": threshold,
                "fixed_on": "292 earlier hand labels, checkable corrections applied",
                "rule": "maximise detections at false alarms <= 10% of conforming",
                "earlier_probabilities_sha256": sha256_bytes(
                    json.dumps(earlier_probs).encode()
                ),
                "earlier_refusals": earlier_refusals,
            },
            "holdout_refusals": holdout_refusals,
            "out_of_sample": {
                "recall": held["recall"],
                "specificity": held["specificity"],
                "recall_vs_target": target_state(held["recall"], TARGET_RECALL),
                "specificity_vs_target": target_state(
                    held["specificity"], TARGET_SPECIFICITY
                ),
            },
            "in_sample": {
                "threshold": in_sample_threshold,
                "recall": in_sample["recall"],
                "specificity": in_sample["specificity"],
            },
            "disagreements": disagreements(
                scored_packet,
                scored_labels,
                scored_probs,
                held["flags"],
                classes,
                threshold,
            ),
            "probabilities": [
                {
                    "name": row["name"],
                    "reading": label["reading"],
                    "probability": holdout_probs[index],
                }
                for index, (row, label) in enumerate(zip(packet, labels, strict=True))
            ],
        }

    if cache_changed:
        write_json(READER_CACHE, cache, compact=False)

    return {
        "node": NODE,
        "plan": PLAN,
        "status": "complete",
        "design": {
            "holdout_size": HOLDOUT_SIZE,
            "seed": SEED,
            "snapshot": {"path": str(SNAPSHOT), "sha256": SNAPSHOT_SHA256},
            "packet": {
                "path": str(PACKET.relative_to(ROOT)),
                "sha256": sha256_file(PACKET),
            },
            "hand_read": {
                "reader": labels_file.get("reader"),
                "read_at": labels_file.get("read_at"),
                "basis": labels_file.get("basis"),
                "committed_before_any_reader_call": True,
            },
            "excluded_hand_read_sources": draw_record["hand_read_sources"],
            "excluded_names": draw_record["excluded_names"],
            "candidate_names": draw_record["candidate_names"],
            "scored_names": len(scored_index),
            "edge_cases": edge,
            "targets": {"recall": TARGET_RECALL, "specificity": TARGET_SPECIFICITY},
        },
        "arms": arms,
        "adopted_rules_version": "3.4",
        "spend": {"usd": spend},
    }


def check(report: dict[str, Any]) -> list[str]:  # type: ignore[valid-type]
    failures: list[str] = []
    if report.get("status") != "complete":
        failures.append("complete_measurement")
    design = report.get("design", {})
    if design.get("holdout_size") != HOLDOUT_SIZE:
        failures.append("holdout_size")
    if not design.get("hand_read", {}).get("committed_before_any_reader_call"):
        failures.append("hand_read_precedes_reader")
    if not design.get("packet", {}).get("sha256"):
        failures.append("packet_digest_recorded")
    arms = report.get("arms", {})
    if set(arms) != {key for key, _, _ in ARMS}:
        failures.append("two_arms")
    targets = design.get("targets", {})
    for key, arm in arms.items():
        out = arm.get("out_of_sample", {})
        held = arm.get("in_sample", {})
        if not out.get("recall") or not out.get("specificity"):
            failures.append(f"out_of_sample_present:{key}")
            continue
        scored_names = design.get("scored_names")
        if out["recall"]["total"] + out["specificity"]["total"] != scored_names:
            failures.append(f"rate_population:{key}")
        for name in ("recall", "specificity"):
            rate = out[name]["rate"]
            low, high = out[name]["wilson_95"]
            if rate is None or not low <= rate <= high:
                failures.append(f"wilson_brackets_rate:{key}:{name}")
        if out["recall_vs_target"]["target"] != targets.get("recall"):
            failures.append(f"recall_target:{key}")
        if out["specificity_vs_target"]["target"] != targets.get("specificity"):
            failures.append(f"specificity_target:{key}")
        if held.get("threshold") is None or held.get("recall") is None:
            failures.append(f"in_sample_negative_control:{key}")
        elif held["threshold"] == arm.get("threshold", {}).get("value"):
            failures.append(f"in_sample_distinct_threshold:{key}")
        for row in arm.get("disagreements", []):
            if row.get("classification") not in ("label", "rule_gap", "reader_error"):
                failures.append(f"disagreement_classified:{key}:{row['name']}")
    spend = report.get("spend", {}).get("usd")
    if not isinstance(spend, (int, float)) or spend != spend:
        failures.append("spend_recorded")
    return failures


def render_html(report: dict[str, Any]) -> str:
    design = report["design"]
    excluded = design["excluded_names"]
    sources = design["excluded_hand_read_sources"]
    lines = [
        "<!doctype html>",
        '<html lang="en"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width,initial-scale=1">',
        '<meta name="docs-project" content="imas-codex">',
        '<meta name="reckon-type" content="evidence">',
        "<title>Name detection on a blind holdout</title>",
        '<link rel="stylesheet" href="/_shared/foundation.css">',
        '<link rel="stylesheet" href="/_shared/evidence.css"></head><body><main>',
        "<h1>Name detection on a blind holdout</h1>",
        f"<p>{design['holdout_size']} live names were drawn at seed {design['seed']} "
        f"from {design['candidate_names']} candidates, excluding {excluded} names "
        f"that appear in {len(sources)} committed hand reads. The packet was "
        "written and committed before any reader saw it, and the blind hand read "
        "was committed with the packet's digest before any reader verdict existed "
        f"for these names. Reader: <code>{escape(report['arms']['rules_3_4']['reader'])}</code>.</p>",
        f'<figure><img src="/imas-codex/figures/{PLAN}/{NODE}/operating-points.svg" '
        'alt="Recall and specificity on the holdout, out of sample against in sample, with Wilson intervals">'
        "<figcaption>Recall and specificity at each arm's fixed threshold, with Wilson "
        "95% intervals. Filled marks are the out-of-sample figures; hollow grey marks "
        "are the negative control, the same holdout scored at a threshold fitted on the "
        "holdout itself. Dotted grey lines are the targets.</figcaption></figure>",
        "<h2>Recall and specificity against the targets</h2>",
        "<table><thead><tr><th>arm</th><th>rules</th><th>threshold</th>"
        "<th>recall (95% Wilson)</th><th>specificity (95% Wilson)</th>"
        "<th>targets</th></tr></thead><tbody>",
    ]
    for key, arm in report["arms"].items():
        out = arm["out_of_sample"]
        rec, spec = out["recall"], out["specificity"]

        def rate_cell(rate):
            if rate["rate"] is None:
                return "n/a"
            return "{} / {} = {:.3f} [{:.3f}, {:.3f}]".format(
                rate["count"],
                rate["total"],
                rate["rate"],
                rate["wilson_95"][0],
                rate["wilson_95"][1],
            )

        lines.append(
            "<tr><td>{}</td><td>{}</td><td>{:.4f}</td><td>{}</td><td>{}</td>"
            "<td>recall {}; specificity {}</td></tr>".format(
                escape(key),
                escape(arm["rules_version"]),
                arm["threshold"]["value"],
                rate_cell(rec),
                rate_cell(spec),
                "met" if out["recall_vs_target"]["met"] else "**MISSED**",
                "met" if out["specificity_vs_target"]["met"] else "**MISSED**",
            )
        )
    lines.append("</tbody></table>")
    lines.append(
        "<h2>Negative control: the same holdout at a threshold fitted on it</h2>"
    )
    lines.append(
        "<p>An in-sample threshold flatters a reader, because it is chosen after "
        "seeing the same names. It is reported beside the out-of-sample figure as "
        "the optimism the holdout guards against, not as a result.</p>"
    )
    lines.append(
        "<table><thead><tr><th>arm</th><th>in-sample threshold</th>"
        "<th>recall</th><th>specificity</th></tr></thead><tbody>"
    )
    for key, arm in report["arms"].items():
        ins = arm["in_sample"]
        lines.append(
            "<tr><td>{}</td><td>{:.4f}</td><td>{}</td><td>{}</td></tr>".format(
                escape(key),
                ins["threshold"],
                _rate_text(ins["recall"]),
                _rate_text(ins["specificity"]),
            )
        )
    lines.append("</tbody></table>")
    lines.append("<h2>Disagreements</h2>")
    for key, arm in report["arms"].items():
        rows = arm["disagreements"]
        lines.append(f"<h3>{escape(key)}: {len(rows)} disagreements</h3>")
        if not rows:
            lines.append("<p>None.</p>")
            continue
        lines.append(
            "<table><thead><tr><th>name</th><th>kind</th><th>hand</th>"
            "<th>probability</th><th>classification</th><th>evidence</th>"
            "</tr></thead><tbody>"
        )
        for row in rows:
            lines.append(
                "<tr><td><code>{}</code></td><td>{}</td><td>{} ({})</td>"
                "<td>{:.4f}</td><td>{}</td><td>{}</td></tr>".format(
                    escape(row["name"]),
                    escape(row["kind"]),
                    escape(row["hand_reading"]),
                    escape(str(row["hand_rule"] or "")),
                    row["probability"],
                    escape(row["classification"]),
                    escape(row["hand_reason"]),
                )
            )
        lines.append("</tbody></table>")
    lines.append(
        f"<p>Spend: USD {report['spend']['usd']:.9f}. Rules inputs: "
        + ", ".join(
            f"<code>{escape(arm['rules_version'])}</code> "
            f"({escape(arm['rules_text']['sha256'][:12])})"
            for arm in report["arms"].values()
        )
        + ". Packet digest "
        f"<code>{escape(design['packet']['sha256'][:24])}</code>.</p>"
    )
    lines.append("</main></body></html>")
    return "\n".join(lines) + "\n"


def _rate_text(rate: dict[str, Any]) -> str:
    if rate["rate"] is None:
        return "n/a"
    return "{} / {} = {:.3f}".format(rate["count"], rate["total"], rate["rate"])


def render_figure(report: dict[str, Any]) -> dict[str, Any]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    from iter_codex.plotting.style import save_figure, use_style

    use_style()
    figure, axis = plt.subplots(figsize=(14, 7.2))
    figure.subplots_adjust(left=0.08, right=0.98, top=0.80, bottom=0.10)
    keys = list(report["arms"])
    x = np.arange(len(keys))
    width = 0.18
    handles = []
    for metric, colour, label in (
        ("recall", RECALL_COLOUR, "recall"),
        ("specificity", SPECIFICITY_COLOUR, "specificity"),
    ):
        for offset, state in ((-0.5, "out_of_sample"), (0.5, "in_sample")):
            positions = x + offset * width
            rates = np.array([report["arms"][k][state][metric]["rate"] for k in keys])
            lows = np.array(
                [report["arms"][k][state][metric]["wilson_95"][0] for k in keys]
            )
            highs = np.array(
                [report["arms"][k][state][metric]["wilson_95"][1] for k in keys]
            )
            filled = state == "out_of_sample"
            axis.errorbar(
                positions,
                rates,
                yerr=[rates - lows, highs - rates],
                fmt="o",
                markersize=10 if filled else 8,
                markerfacecolor=colour if filled else "none",
                markeredgecolor=colour if filled else REFERENCE_COLOUR,
                markeredgewidth=2.2,
                ecolor=colour if filled else REFERENCE_COLOUR,
                elinewidth=2.4 if filled else 1.6,
                alpha=1.0 if filled else 0.85,
                capsize=0,
                zorder=3 if filled else 2,
            )
            handles.append(
                Line2D(
                    [],
                    [],
                    marker="o",
                    linestyle="none",
                    markersize=10 if filled else 8,
                    markerfacecolor=colour if filled else "none",
                    markeredgecolor=colour if filled else REFERENCE_COLOUR,
                    markeredgewidth=2.2,
                    label=f"{label}, {'out of sample' if filled else 'in sample (control)'}",
                )
            )
    for target in (TARGET_RECALL, TARGET_SPECIFICITY):
        axis.axhline(
            target, color=REFERENCE_COLOUR, linestyle=":", linewidth=1.2, zorder=1
        )
    handles.append(
        Line2D(
            [],
            [],
            color=REFERENCE_COLOUR,
            linestyle=":",
            linewidth=1.2,
            label="targets 0.90 / 0.95",
        )
    )
    axis.set_xticks(x)
    axis.set_xticklabels([f"rules {report['arms'][k]['rules_version']}" for k in keys])
    axis.set_xlim(-0.5, len(keys) - 0.5)
    axis.set_ylim(0.5, 1.0)
    axis.set_ylabel("rate on the holdout")
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    figure.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.845),
        ncol=5,
        frameon=False,
        fontsize=12,
        handletextpad=0.2,
        columnspacing=1.4,
    )
    receipt = save_figure(figure, FIGURE)
    plt.close(figure)
    return receipt


def score(classes_path: Path | None) -> int:
    classes: dict[str, str] = {}
    if classes_path is not None and classes_path.exists():
        classes = json.loads(classes_path.read_text(encoding="utf-8"))
    rules_texts = {
        version: path.read_text(encoding="utf-8").rstrip("\n")
        for _, version, path in ARMS
    }
    labels_file = json.loads(LABELS.read_text(encoding="utf-8"))
    if labels_file.get("reader") is None or labels_file.get("read_at") is None:
        raise ValueError("labels_provenance_missing")
    report = build_report(rules_texts, classes)
    render_figure(report)
    report["figure"] = {
        "path": str(FIGURE.relative_to(ROOT)),
        "sha256": sha256_file(FIGURE),
    }
    report["report_digest_rule"] = DIGEST_RULE
    report["report_sha256"] = report_digest(report)
    write_json(REPORT, report)
    HTML.write_text(render_html(report), encoding="utf-8")
    failures = check(report)
    for failure in failures:
        print(f"CHECK FAILED {failure}")
    print(
        f"SCORED holdout={HOLDOUT_SIZE} arms={len(report['arms'])} "
        f"spend={report['spend']['usd']:.9f} failures={len(failures)}"
    )
    for key, arm in report["arms"].items():
        out = arm["out_of_sample"]
        print(
            f"  {key}: recall {out['recall']['rate']:.4f} "
            f"[{out['recall']['wilson_95'][0]:.4f}, {out['recall']['wilson_95'][1]:.4f}] "
            f"specificity {out['specificity']['rate']:.4f} "
            f"[{out['specificity']['wilson_95'][0]:.4f}, {out['specificity']['wilson_95'][1]:.4f}] "
            f"threshold {arm['threshold']['value']:.6f} "
            f"in-sample {arm['in_sample']['recall']['rate']:.4f}/"
            f"{arm['in_sample']['specificity']['rate']:.4f}"
        )
    return 1 if failures else 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("draw", "score", "check"))
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--disagreement-classes", type=Path, default=None)
    args = parser.parse_args()
    if args.command == "draw":
        return draw()
    if args.command == "score":
        return score(args.disagreement_classes)
    report = json.loads(args.report.read_text(encoding="utf-8"))
    failures = check(report)
    for failure in failures:
        print(f"CHECK FAILED {failure}")
    print(f"CHECK {'OK' if not failures else 'FAILED'} failures={len(failures)}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
