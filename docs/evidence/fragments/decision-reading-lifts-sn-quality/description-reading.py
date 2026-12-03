"""Measure decision readers on description-against-name agreement.

A description is defective when it contradicts the name, the unit or the DD
source descriptions, states a different quantity, or leaves out a qualifier the
quantity needs to be identified. This script draws a labelled population from
committed two-reader blind hand labels, scores the existing deterministic
documentation gates as the baseline arm and several decision models on it, and
measures whether a model reads the description *against its name* by scoring
the same items with descriptions swapped between names.

The statistics come from :mod:`iter_codex.standard_names.reader_measurement`;
this script supplies only a population, a question, a label set with provenance
and a control, which is the division the harness declares.

Run::

    python description-reading.py --run <run-dir>
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter
from html import escape
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from iter_codex.discovery.base import llm as decision_transport  # noqa: E402
from iter_codex.discovery.base.evaluation import bootstrap_interval  # noqa: E402
from iter_codex.discovery.base.judgment import decide_batch  # noqa: E402
from iter_codex.standard_names.docs_gates import score_documentation  # noqa: E402
from iter_codex.standard_names.name_reading import _row_text  # noqa: E402
from iter_codex.standard_names.reader_measurement import (  # noqa: E402
    ArmScores,
    LabelSet,
    Population,
    QuestionForm,
    measure,
)

FRAGMENTS = Path(__file__).parent
SNAPSHOT = Path("/home/ITER/mcintos/.cache/imas-codex-name-reading/live-names.jsonl")
SNAPSHOT_SHA256 = "4cfd75de2aa3e1120b3437c88375a419d45b545475cd21e2c6ed42a7e5ebe428"
AGREEMENT = (
    ROOT
    / "docs/evidence/fragments/sn-name-definition-catalog-reading/two-reader-agreement.json"
)
#: Blind sheets the hand readers judged, by the ``source`` their labels carry.
#: The label is a verdict on the sheet's own text, so the measurement must put
#: that text to a reader rather than the live catalog's current prose, which the
#: documentation pipeline has rewritten for many of the same names.
SHEETS = {
    "catalog-sheets": ROOT
    / "docs/evidence/fragments/sn-name-definition-catalog-reading",
    "first-sample": ROOT / "docs/evidence/fragments/sn-name-definition-second-reading",
    "fresh-sample": ROOT / "docs/evidence/fragments/sn-name-definition-fresh-labels",
}
RULES_FILE = ROOT / "iter_codex/llm/config/sn_composition_rules.yaml"

#: Rendered as the measurement's arms, one per decision model.
MODELS = (
    "perplexity/pplx-decider-v1.3:free",
    "typesafe/jev-1.14",
    "google/gemini-decision-1",
    "openai/gpt-6-luna-decisions",
    "liquid/d1.3-ultra",
)
BASELINE = "existing documentation scoring"
DEFAULT_LIMIT = 1000
SEED_ROTATIONS = 3
CONCURRENCY = 12
SPEND_CEILING_USD = 5.0
BOOTSTRAPS = 2000

KINDS = (
    "contradicts_name",
    "contradicts_unit",
    "contradicts_source",
    "different_quantity",
    "omits_identification",
    "conforms",
)

# Filled in main: the append-only receipt cache and the per-state endpoint cost.
RECEIPTS: Receipts
_STATE_COST: dict[str, float] = {}
_REFUSED: set[str] = set()


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def state_hash(state: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(state, sort_keys=True).encode()).hexdigest()


def description_rules_text() -> str:
    """The rules whose own ``affects`` names descriptions or documentation.

    Read from the same rules file the naming reader renders, so a ruling that
    changes a description rule reaches this measurement at the version that
    carries it.
    """
    import yaml

    config = yaml.safe_load(RULES_FILE.read_text())
    version = str(config.get("version") or "unknown")
    parts = [f"Description rules version: {version}", ""]
    for rule in config.get("composition_rules") or []:
        affects = {str(item) for item in rule.get("affects") or []}
        if not ({"description", "documentation"} & affects):
            continue
        parts.append(f"## {rule.get('id')} {rule.get('title')}")
        parts.append(str(rule.get("rule") or "").strip())
        good = rule.get("examples_good") or ()
        bad = rule.get("examples_broken") or rule.get("examples_bad") or ()
        if good:
            parts.append("Good: " + ", ".join(f"`{item}`" for item in good))
        if bad:
            parts.append("Bad: " + ", ".join(f"`{item}`" for item in bad))
        parts.append("")
    return "\n".join(parts).strip()


def question_set(with_kind: bool = False) -> dict[str, Any]:
    """One defect question, and on the live pass its defect kind."""
    text = (
        "Read the name, unit, definition and documentation together, and the DD "
        "source descriptions where they are given. Does this description "
        "CONTRADICT the name, the unit or the source descriptions, STATE A "
        "DIFFERENT QUANTITY than the "
        "name, or LEAVE OUT a qualifier the quantity needs to be identified? "
        "A description that adds detail the name does not restrict is not "
        "defective. Return the probability that the description is defective."
        "\n\nDescription rules:\n" + description_rules_text()
    )
    questions: dict[str, Any] = {"defect": {"type": "noul", "instructions": text}}
    if with_kind:
        questions["kind"] = {
            "type": "choice",
            "instructions": (
                "Which single defect kind does the description show? Choose "
                "conforms when it shows none."
            ),
            "criteria": {
                "contradicts_name": "The description contradicts what the name states.",
                "contradicts_unit": "The description gives or implies a unit other than the stated unit.",
                "contradicts_source": "The description contradicts the DD source description.",
                "different_quantity": "The description describes a different quantity.",
                "omits_identification": "The description omits a qualifier the quantity needs to be identified.",
                "conforms": "The description is consistent with the name, unit and sources.",
            },
        }
    return questions


def load_live() -> dict[str, dict[str, Any]]:
    if digest(SNAPSHOT) != SNAPSHOT_SHA256:
        raise ValueError("live snapshot digest does not match the pinned value")
    return {r["sn_id"]: r for r in map(json.loads, SNAPSHOT.read_text().splitlines())}


def load_sheets() -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    """Every blind-sheet item, keyed by name, with the file that carries it.

    Each item is the exact text a hand reader judged, so a label cannot be
    stale with respect to a later documentation rewrite.
    """
    items: dict[str, dict[str, Any]] = {}
    citations: dict[str, str] = {}
    for directory in SHEETS.values():
        if not directory.is_dir():
            continue
        paths = sorted(directory.glob("sheet-part-*.json")) + sorted(
            directory.glob("blind-sheet-part-*.json")
        )
        for path in paths:
            doc = json.loads(path.read_text())
            for item in doc.get("items") or ():
                name = item.get("name") or item.get("sn_id")
                if not name or name in items:
                    continue
                items[name] = {
                    "sn_id": name,
                    "unit": item.get("unit") or "",
                    "description": item.get("description") or "",
                    "documentation": item.get("documentation") or "",
                }
                citations[name] = str(path.relative_to(ROOT))
    return items, citations


_KIND_OF_CLASS = {
    "agrees": "conforms",
    "qualifier-missing-from-name": "omits_identification",
    "abstract-parent-as-quantity": "different_quantity",
    "definition-narrower-than-name": "different_quantity",
    "unit-does-not-fit-name": "contradicts_unit",
}


def _consensus_kind(row: dict[str, Any]) -> str:
    if row["verdict"] == "agreeing":
        return "conforms"
    first = _KIND_OF_CLASS.get(row["reader_a"], "different_quantity")
    second = _KIND_OF_CLASS.get(row["reader_b"], "different_quantity")
    return first if first == second else "different_quantity"


def consensus_labels(
    sheets: dict[str, dict[str, Any]],
    citations: dict[str, str],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Consensus labels with per-item provenance, from two blind hand reads.

    Only items both readers agree on carry a label; a disputed item is left
    unlabelled because the reference it would supply is contested. The label is
    a verdict on the sheet text the readers saw, so an item whose sheet text is
    not committed here is excluded rather than labelled against other prose.
    """
    agreement = json.loads(AGREEMENT.read_text())
    items: list[dict[str, Any]] = []
    excluded: Counter[str] = Counter()
    for row in agreement["rows"]:
        name = row["name"]
        if row["verdict"] not in ("agreeing", "mismatched"):
            excluded["disputed"] += 1
            continue
        if name not in sheets:
            excluded["no_committed_sheet_text"] += 1
            continue
        items.append(
            {
                "name": name,
                "label": 1 if row["verdict"] == "mismatched" else 0,
                "kind": _consensus_kind(row),
                "provenance": {
                    "source": row["source"],
                    "sheet": citations[name],
                    "reader_a": row["reader_a"],
                    "reader_b": row["reader_b"],
                    "verdict": row["verdict"],
                },
            }
        )
    return items, dict(excluded)


def sample(
    items: list[dict[str, Any]], limit: int
) -> tuple[list[dict[str, Any]], dict]:
    """Every positive, and a seeded sample of negatives that fills the limit."""
    positives = sorted((i for i in items if i["label"] == 1), key=lambda i: i["name"])
    negatives = sorted((i for i in items if i["label"] == 0), key=lambda i: i["name"])
    if len(positives) >= limit:
        half = limit // 2
        ranked_positives = sorted(
            positives, key=lambda i: hashlib.sha256(i["name"].encode()).hexdigest()
        )
        ranked_negatives = sorted(
            negatives, key=lambda i: hashlib.sha256(i["name"].encode()).hexdigest()
        )
        chosen = ranked_positives[:half] + ranked_negatives[: limit - half]
    else:
        wanted = limit - len(positives)
        if wanted >= len(negatives):
            chosen = positives + negatives
        else:
            ranked = sorted(
                negatives,
                key=lambda i: hashlib.sha256(i["name"].encode()).hexdigest(),
            )
            chosen = positives + ranked[:wanted]
    chosen.sort(key=lambda i: i["name"])
    return chosen, {
        "positives_available": len(positives),
        "negatives_available": len(negatives),
        "positives_used": sum(1 for i in chosen if i["label"] == 1),
        "negatives_used": sum(1 for i in chosen if i["label"] == 0),
    }


def text_drift(
    chosen: list[dict[str, Any]],
    sheets: dict[str, dict[str, Any]],
    records: dict[str, dict[str, Any]],
) -> dict[str, int]:
    """How many labelled items carry text the live catalog no longer states.

    The label is a verdict on the sheet's text. Where the live catalog's
    description has since changed, the label is still valid for the sheet text
    and says nothing about the current description, so the measurement must not
    apply it to the live prose. Counting it here keeps the distinction visible.
    """
    counts: Counter[str] = Counter()
    for item in chosen:
        name = item["name"]
        if name not in records:
            counts["not_in_live_catalog"] += 1
            continue
        sheet_text = " ".join((sheets[name].get("description") or "").split())
        live_text = " ".join((records[name].get("description") or "").split())
        if sheet_text == live_text:
            counts["unchanged"] += 1
        else:
            counts["changed"] += 1
            counts[
                "changed_defective" if item["label"] == 1 else "changed_conforming"
            ] += 1
    return dict(counts)


def rotation_of(name: str) -> int:
    return int(hashlib.sha256(name.encode()).hexdigest()[:8], 16) % SEED_ROTATIONS


def swapped_record(target: dict[str, Any], donor: dict[str, Any]) -> dict[str, Any]:
    """The target's name and unit carrying the donor's description prose.

    The name, unit and source descriptions stay the target's, so a correct
    reader still has the evidence it needs to see the description does not
    describe that quantity.
    """
    row = dict(target)
    row["description"] = donor.get("description") or ""
    row["documentation"] = donor.get("documentation") or ""
    return row


def donor_indices(
    chosen: list[dict[str, Any]], records: dict[str, dict[str, Any]]
) -> list[int]:
    """For each item, a donor from a different unit, each donor used exactly once.

    Ordering items by unit makes each unit a contiguous block. Rotating by the
    largest block length lands every item outside its own block, so no pair
    shares a unit whenever more than one unit is present.
    """
    order = sorted(
        range(len(chosen)),
        key=lambda i: (records[chosen[i]["name"]].get("unit") or "", chosen[i]["name"]),
    )
    blocks: Counter[str] = Counter(
        records[chosen[i]["name"]].get("unit") or "" for i in order
    )
    largest = max(blocks.values()) if blocks else 0
    donors = [0] * len(chosen)
    if len(blocks) > 1 and 0 < largest < len(chosen):
        for position, index in enumerate(order):
            donors[index] = order[(position + largest) % len(order)]
    else:
        for position, index in enumerate(order):
            donors[index] = order[(position + 1) % len(order)]
    return donors


class Receipts:
    """Append-only cache of every decision answer, keyed by model and state."""

    def __init__(self, path: Path):
        self.path = path
        self.rows: dict[tuple[str, str], dict[str, Any]] = {}
        if path.exists():
            for line in path.read_text().splitlines():
                row = json.loads(line)
                self.rows[(row["model"], row["state_sha256"])] = row

    def get(self, model: str, state: dict[str, Any]) -> dict[str, Any] | None:
        return self.rows.get((model, state_hash(state)))

    def save(self, row: dict[str, Any]) -> None:
        with self.path.open("a") as handle:
            handle.write(json.dumps(row) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        self.rows[(row["model"], row["state_sha256"])] = row

    @property
    def spend(self) -> float:
        return float(sum(row.get("usd") or 0.0 for row in self.rows.values()))


def _install_cost_hook() -> None:
    """Record each served response's reported cost by the state it answered.

    The batch returns one summed cost, which cannot be attributed to an arm
    without this seam; reading the response body is how the bake-off records
    spend and refusals, so the two measurements account the same way.
    """
    original = decision_transport._apost_decisions

    async def observed(headers, body, timeout):
        response = await original(headers, body, timeout)
        try:
            payload = response.json()
        except ValueError:
            payload = {}
        usage = payload.get("usage") or {}
        cost = usage.get("cost")
        if isinstance(cost, int | float) and not isinstance(cost, bool):
            _STATE_COST[state_hash(body["state"])] = float(cost)
        for answer in (payload.get("answers") or {}).values():
            if isinstance(answer, dict) and answer.get("type") == "refusal":
                _REFUSED.add(state_hash(body["state"]))
        return response

    decision_transport._apost_decisions = observed


async def judge(
    model: str, states: list[dict[str, Any]], questions: dict[str, Any]
) -> list[dict[str, Any] | None]:
    """One answer or refusal per state, from the cache or the endpoint.

    A state with no cached answer is asked; a failed call leaves the state
    unanswered and is retried once in a second pass before it is recorded as a
    refusal, so one transient fault does not silently shrink an arm.
    """
    missing = [
        i for i, state in enumerate(states) if RECEIPTS.get(model, state) is None
    ]
    for _attempt in range(2):
        chunked = [
            missing[start : start + CONCURRENCY]
            for start in range(0, len(missing), CONCURRENCY)
        ]
        for chunk in chunked:
            answers, _ = await decide_batch(
                [states[i] for i in chunk],
                questions,
                model=model,
                service="standard-names",
                concurrency=CONCURRENCY,
                budget_seconds=300,
            )
            for index, outcome in zip(chunk, answers, strict=True):
                if outcome is None and state_hash(states[index]) not in _REFUSED:
                    continue
                served, cost = (None, 0.0) if outcome is None else outcome
                RECEIPTS.save(
                    {
                        "model": model,
                        "state_sha256": state_hash(states[index]),
                        "answers": served,
                        "usd": float(cost),
                        "refusal": outcome is None,
                        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    }
                )
            if RECEIPTS.spend > SPEND_CEILING_USD:
                raise ValueError(f"spend ceiling exceeded: {RECEIPTS.spend:.4f}")
        missing = [
            i for i, state in enumerate(states) if RECEIPTS.get(model, state) is None
        ]
        if not missing:
            break
    for index in missing:
        RECEIPTS.save(
            {
                "model": model,
                "state_sha256": state_hash(states[index]),
                "answers": None,
                "usd": _STATE_COST.get(state_hash(states[index]), 0.0),
                "refusal": False,
                "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
        )
    return [RECEIPTS.get(model, state) for state in states]


def probabilities(rows: list[dict[str, Any] | None]) -> list[float | None]:
    values: list[float | None] = []
    for row in rows:
        answers = row["answers"] if row else None
        if not answers or answers.get("defect", {}).get("type") != "noul":
            values.append(None)
            continue
        values.append(float(answers["defect"]["noul"]))
    return values


def baseline_probabilities(records: list[dict[str, Any]]) -> list[float | None]:
    values: list[float | None] = []
    for record in records:
        text = str(record.get("documentation") or record.get("description") or "")
        try:
            score = score_documentation(text, documenting_name=record.get("sn_id"))
        except Exception:  # a scorer fault is a refusal, never a silent pass
            values.append(None)
            continue
        values.append(1.0 if score.failed_count else 0.0)
    return values


def separation(
    true_values: list[float | None], swapped_values: list[float | None]
) -> dict[str, Any]:
    """Paired mean increase of defect probability on swapped descriptions."""
    pairs = [
        (t, s)
        for t, s in zip(true_values, swapped_values, strict=True)
        if t is not None and s is not None
    ]
    if not pairs:
        return {
            "pairs": 0,
            "mean_increase": None,
            "separated": False,
            "paired_bootstrap_95": [None, None],
        }
    true_array = np.array([t for t, _ in pairs], dtype=float)
    swapped_array = np.array([s for _, s in pairs], dtype=float)
    draw = bootstrap_interval(
        np.zeros(len(pairs)),
        swapped_array,
        scores_b=true_array,
        statistic=lambda _labels, scores: float(np.mean(scores)),
        n_resamples=BOOTSTRAPS,
        seed=20261208,
        level=0.95,
    )
    increase = float(swapped_array.mean() - true_array.mean())
    return {
        "pairs": len(pairs),
        "true_mean": float(true_array.mean()),
        "swapped_mean": float(swapped_array.mean()),
        "mean_increase": increase,
        "paired_bootstrap_95": [draw["lower"], draw["upper"]],
        "separated": bool(
            draw["lower"] is not None and draw["lower"] > 0 and increase >= 0.3
        ),
        "criterion": "mean swapped minus true at least 0.30 and paired bootstrap lower bound above zero",
    }


def _curve(labels: np.ndarray, scores: np.ndarray) -> tuple[list[float], list[float]]:
    available = scores >= 0
    positives = max(int((labels == 1).sum()), 1)
    negatives = max(int((labels == 0).sum()), 1)
    answered_positive = int((labels[available] == 1).sum())
    answered_negative = int((labels[available] == 0).sum())
    if not answered_positive or not answered_negative:
        return [0.0, 1.0], [0.0, 0.0]
    from sklearn.metrics import roc_curve

    x, y, _ = roc_curve(labels[available], scores[available])
    x = list(np.asarray(x) * (answered_negative / negatives))
    y = list(np.asarray(y) * (answered_positive / positives))
    if x[-1] < 1:
        x.append(1.0)
        y.append(y[-1])
    return x, y


def _short(name: str) -> str:
    if name == BASELINE:
        return "existing gates"
    return name.split("/", 1)[-1].replace(":free", "")


def render_figure(record: dict[str, Any], path: Path) -> dict[str, Any]:
    os.environ.setdefault(
        "MPLCONFIGDIR", str(Path(os.environ.get("TMPDIR", "/tmp")) / "mpl-config")
    )
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from iter_codex.plotting import style

    style.use_style()
    arms = record["arms"]
    colours = ["#929292", "#2878a5", "#2e8b57", "#b8327e", "#6a4c93", "#c8662a"]
    figure, (left, right) = plt.subplots(
        1, 2, figsize=style.CANVAS, dpi=100, gridspec_kw={"wspace": 0.34}
    )
    handles = []
    for colour, arm in zip(colours[: len(arms)], arms, strict=True):
        curve = arm["curve"]
        (line,) = left.plot(
            curve["false_alarm"],
            curve["detection"],
            color=colour,
            linewidth=2.2 if arm["arm"] == BASELINE else 3.0,
            linestyle="--" if arm["arm"] == BASELINE else "-",
            zorder=3,
        )
        line.set_label(f"{arm['short']} {arm['area']['value']:.2f}")
        handles.append(line)
    left.plot([0, 1], [0, 1], linestyle=":", color="#929292", linewidth=1.2, zorder=2)
    left.set_xlabel("false-alarm rate [–]")
    left.set_ylabel("recall of defective descriptions [–]")
    left.set_xlim(0, 1)
    left.set_ylim(0, 1)

    positions = list(range(len(arms)))
    for position, arm in zip(positions, arms, strict=True):
        control = record["negative_control_by_arm"][arm["arm"]]
        colour = colours[position]
        right.plot(
            [control["true_mean"], control["swapped_mean"]],
            [position, position],
            color=colour,
            linewidth=3.0,
            zorder=3,
        )
        right.plot(
            control["true_mean"],
            position,
            "o",
            color="white",
            markeredgecolor=colour,
            markersize=7,
            zorder=4,
        )
        right.plot(
            control["swapped_mean"], position, "o", color=colour, markersize=7, zorder=4
        )
    right.axvline(0.3, linestyle=":", color="#929292", linewidth=1.2, zorder=1)
    right.set_xlabel("mean defect probability [–]")
    right.set_xlim(0, 1)
    right.set_ylim(-0.6, len(arms) - 0.4)
    right.set_yticks(positions)
    right.set_yticklabels([arm["short"] for arm in arms])
    for axis in (left, right):
        axis.spines[["top", "right"]].set_visible(False)
    figure.legend(
        handles=handles,
        loc="upper center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 1.02),
    )
    receipt = style.save_figure(figure, path)
    plt.close(figure)
    return receipt


def render_html(record: dict[str, Any]) -> str:
    def rate(value: dict[str, Any] | None) -> str:
        if not value or value.get("rate") is None:
            return "unattainable"
        return (
            f"{value['count']}/{value['total']} ({value['rate']:.1%}; "
            f"{value['wilson_95'][0]:.1%}–{value['wilson_95'][1]:.1%})"
        )

    rows = []
    for arm in record["arms"]:
        held = [r["held_out"] for r in arm["rotations"] if r["held_out"]]
        recalls = [h["recall"]["rate"] for h in held if h["recall"]["rate"] is not None]
        specificities = [
            h["specificity"]["rate"]
            for h in held
            if h["specificity"]["rate"] is not None
        ]
        control = record["negative_control_by_arm"][arm["arm"]]
        pooled = arm["pooled"]["rates"]
        rows.append(
            "<tr>"
            f"<td>{escape(arm['arm'])}</td>"
            f"<td>{arm['area']['value']:.3f} [{arm['area']['bootstrap_95'][0]:.3f}, {arm['area']['bootstrap_95'][1]:.3f}]</td>"
            f"<td>{_mean(recalls)}</td><td>{_mean(specificities)}</td>"
            f"<td>{rate(pooled['recall'] if pooled else None)}</td>"
            f"<td>{rate(pooled['specificity'] if pooled else None)}</td>"
            f"<td>{_fmt(control['mean_increase'])} [{_fmt(control['paired_bootstrap_95'][0])}, {_fmt(control['paired_bootstrap_95'][1])}]</td>"
            f"<td>{'yes' if control['separated'] else 'NO — not reading the description against its name'}</td>"
            f"<td>${arm['spend_usd']:.4f}</td>"
            "</tr>"
        )
    rotations = []
    for arm in record["arms"]:
        for rotation in arm["rotations"]:
            held = rotation["held_out"]
            rotations.append(
                "<tr>"
                f"<td>{escape(arm['arm'])}</td><td>{rotation['calibration_seed']}</td>"
                f"<td>{rotation['threshold']}</td>"
                f"<td>{rate(held['recall'] if held else None)}</td>"
                f"<td>{rate(held['specificity'] if held else None)}</td></tr>"
            )
    live = record.get("live") or {}
    live_rows = "".join(
        f"<tr><td>{escape(kind)}</td><td>{count}</td></tr>"
        for kind, count in sorted(live.get("by_kind", {}).items())
        if kind not in ("conforms", "unknown")
    )
    best = record["best_reader"]["arm"]
    gate = record.get("suite_gate")
    gate_note = (
        f"<p>The harness suite this measurement rests on passed at revision "
        f"<code>{escape(gate['revision'][:12])}</code>: {escape(gate['summary'])}.</p>"
        if gate
        else ""
    )
    binding = record.get("record_test")
    binding_note = (
        f"<p>The checks binding this record to its labels and figures passed at "
        f"revision <code>{escape(binding['revision'][:12])}</code>: "
        f"{escape(binding['summary'])}.</p>"
        if binding
        else ""
    )
    drift = record["labels"]["drift_against_live"]
    drift_note = (
        f"{drift.get('changed', 0)} of these items state different description "
        f"text in the live catalog than on the committed sheet, "
        f"{drift.get('changed_defective', 0)} of them carrying a defect label, so "
        "those labels are not applied to the live prose; the live pass below reads "
        "the live prose with its own question."
        if drift.get("changed")
        else "Every item's committed sheet text still matches the live catalog."
    )
    node = "decision-reading-lifts-sn-quality-s3"
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="docs-project" content="imas-codex">
<meta name="reckon-type" content="evidence">
<meta name="plan-slug" content="decision-reading-lifts-sn-quality-s3">
<meta name="plan-evidence-for" content="decision-reading-lifts-sn-quality">
<meta name="plan-status" content="building">
<title>Descriptions read against name with decision models</title>
</head><body>
<article id="{node}">
<h1>Descriptions read against name, unit and sources</h1>
{gate_note}{binding_note}
<p>{record["population_size"]} items ({record["labels"]["positives"]} defective, {record["labels"]["negatives"]} conforming), description rules version {record["rules_version"]}. Labels: {escape(record["labels"]["provenance"])}. Enough consistent committed labels existed, so no new hand read was needed: {record["labels"]["sample"]["positives_available"]} defect labels and {record["labels"]["sample"]["negatives_available"]} conforming labels were available, of which {record["labels"]["sample"]["positives_used"]} defect and {record["labels"]["sample"]["negatives_used"]} conforming form the measured population; {record["labels"]["sample"]["dropped_quoted_in_rules_text"]} were dropped because the question text quotes their name. {drift_note}</p>
<figure><img src="/imas-codex/figures/decision-reading-lifts-sn-quality/decision-reading-lifts-sn-quality-s3/description-reading.svg" alt="Detection curves per arm and defect probability on true against swapped descriptions">
<figcaption>Left: detection curve per arm with its detection-curve area. Right: mean defect probability on true pairs (open mark) against descriptions swapped between names (filled mark); the dotted line is the 0.30 separation the control requires.</figcaption></figure>
<table id="{node}-arms"><caption>Every arm on the same {record["population_size"]} items; held-out rates come from three seed rotations with the threshold fitted on one seed and scored on the others</caption><thead><tr><th>arm</th><th>area [95% bootstrap]</th><th>held-out recall (3 rotations)</th><th>held-out specificity</th><th>pooled recall at 10% false alarms</th><th>pooled specificity</th><th>swap increase [95% paired bootstrap]</th><th>separated</th><th>spend</th></tr></thead><tbody>{"".join(rows)}</tbody></table>
<h2>Seed rotations</h2>
<table id="{node}-rotations"><thead><tr><th>arm</th><th>calibration seed</th><th>threshold</th><th>held-out recall</th><th>held-out specificity</th></tr></thead><tbody>{"".join(rotations)}</tbody></table>
<h2>Every live description</h2>
<p>The best reader <code>{escape(best)}</code> read {live.get("read", 0)} live descriptions at the threshold fixed on the labelled set ({live.get("threshold"):.4f}): {live.get("flagged", 0)} flagged, {live.get("unflagged", 0)} conforming, {len(live.get("refusals", []))} refused. Counts are by the flagged items' own defect kind. {live.get("flagged_without_a_defect_kind", 0)} flagged descriptions carry no defect kind because the probability and the categorical answer disagree, so the kind counts cover the rest.</p>
<table id="{node}-live-kinds"><thead><tr><th>defect kind</th><th>count</th></tr></thead><tbody>{live_rows}</tbody></table>
</article>
</body></html>
"""


def _mean(values: list[float]) -> str:
    return f"{sum(values) / len(values):.1%}" if values else "unattainable"


def _fmt(value: float | None) -> str:
    return "unattainable" if value is None else f"{value:.2f}"


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=1, allow_nan=False) + "\n")


async def read_live(
    arm: str, records: dict[str, dict[str, Any]], threshold: float | None
) -> dict[str, Any]:
    """Read every live description with the best reader, counting defect kinds."""
    names = sorted(records)
    states = [{"record": _row_text(records[name])} for name in names]
    rows = await judge(arm, states, question_set(with_kind=True))
    flagged = 0
    by_kind: Counter[str] = Counter()
    refusals: list[str] = []
    for name, row in zip(names, rows, strict=True):
        answers = row["answers"] if row else None
        if not answers:
            refusals.append(name)
            continue
        probability = float(answers["defect"]["noul"])
        if threshold is not None and probability >= threshold:
            flagged += 1
            by_kind[str(answers.get("kind", {}).get("choice", "unknown"))] += 1
    return {
        "arm": arm,
        "threshold": threshold,
        "read": len(names) - len(refusals),
        "flagged": flagged,
        "unflagged": len(names) - len(refusals) - flagged,
        "refusals": refusals,
        "by_kind": dict(by_kind),
        "flagged_without_a_defect_kind": int(
            by_kind.get("conforms", 0) + by_kind.get("unknown", 0)
        ),
        "receipt": str(RECEIPTS.path),
    }


def read_gate_log(path: Path | None) -> dict[str, str] | None:
    """Revision and outcome line from a run log, which reconcile the fragment."""
    if path is None or not path.is_file():
        return None
    text = path.read_text()
    revision = re.search(r"^# revision: (\S+)", text, re.M)
    summaries = [
        line.strip().strip("=").strip()
        for line in text.splitlines()
        if re.search(r"\b\d+ (passed|failed)\b", line)
    ]
    if not (revision and summaries):
        return None
    return {"revision": revision.group(1), "summary": summaries[-1], "log": str(path)}


def main() -> int:
    global RECEIPTS
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT)
    parser.add_argument("--models", nargs="*", default=list(MODELS))
    parser.add_argument("--skip-live", action="store_true")
    parser.add_argument("--suite-log", type=Path)
    parser.add_argument("--record-test-log", type=Path)
    args = parser.parse_args()

    args.run.mkdir(parents=True, exist_ok=True)
    RECEIPTS = Receipts(args.run / "decision-receipts.jsonl")
    _install_cost_hook()

    records = load_live()
    sheets, citations = load_sheets()
    labelled, excluded = consensus_labels(sheets, citations)
    chosen, sample_report = sample(labelled, args.limit)
    question = question_set(with_kind=False)

    # A scored name quoted in the question would put the answer in the prompt;
    # drop such items from the population rather than let the harness refuse it.
    rules_lower = question["defect"]["instructions"]
    kept = []
    for item in chosen:
        pattern = item["name"]
        if pattern in rules_lower:
            excluded["quoted_in_rules_text"] = (
                excluded.get("quoted_in_rules_text", 0) + 1
            )
            continue
        kept.append(item)
    chosen = kept
    # The sample is drawn before names quoted in the rules text are dropped, so
    # its composition must be recounted on what survives the drop.
    sample_report = {
        **sample_report,
        "positives_used": sum(1 for i in chosen if i["label"] == 1),
        "negatives_used": sum(1 for i in chosen if i["label"] == 0),
        "dropped_quoted_in_rules_text": excluded.get("quoted_in_rules_text", 0),
    }
    items = [i["name"] for i in chosen]
    labels = [i["label"] for i in chosen]
    seeds = [rotation_of(name) for name in items]
    population = Population(names=tuple(items), seeds=tuple(seeds))
    judged = {name: sheets[name] for name in items}
    true_states = [{"record": _row_text(judged[name])} for name in items]
    donors = donor_indices(chosen, judged)
    swapped_states = [
        {
            "record": _row_text(
                swapped_record(judged[items[i]], judged[items[donors[i]]])
            )
        }
        for i in range(len(items))
    ]

    provenance = (
        "two independent blind hand reads of each name against its definition, "
        "recorded under docs/evidence/fragments/sn-name-definition-catalog-reading/ "
        "as labels-a-part-NN.json and labels-b-part-NN.json and joined in "
        "two-reader-agreement.json; each label is a verdict on the committed "
        "blind-sheet text cited per item in description-reading-labels.json, not "
        "on the catalog's later prose; only items both readers place in one class "
        "(agreeing or mismatched) carry a label here; no model under test "
        "produced any label"
    )
    label_set = LabelSet(labels=tuple(labels), provenance=provenance)
    planted = LabelSet(
        labels=tuple(0 for _ in items),
        provenance=f"planted labels produced by {args.models[0]} before scoring",
    )

    baseline_true = baseline_probabilities([judged[name] for name in items])
    baseline_swapped = baseline_probabilities(
        [
            swapped_record(judged[items[i]], judged[items[donors[i]]])
            for i in range(len(items))
        ]
    )
    arm_scores = [ArmScores(name=BASELINE, probabilities=tuple(baseline_true))]
    true_by_arm: dict[str, list[float | None]] = {BASELINE: baseline_true}
    swapped_by_arm: dict[str, list[float | None]] = {BASELINE: baseline_swapped}
    spend_by_arm: dict[str, float] = {BASELINE: 0.0}
    for model in args.models:
        rows = asyncio.run(judge(model, true_states, question))
        arm_scores.append(
            ArmScores(name=model, probabilities=tuple(probabilities(rows)))
        )
        true_by_arm[model] = list(arm_scores[-1].probabilities)
        swapped_rows = asyncio.run(judge(model, swapped_states, question))
        swapped_by_arm[model] = probabilities(swapped_rows)
        print(
            f"scored {model}: {len(rows)} states, spend so far ${RECEIPTS.spend:.4f}",
            flush=True,
        )

    raw = measure(
        population=population,
        question=QuestionForm(
            kind="description-defect", text=question["defect"]["instructions"]
        ),
        labels=label_set,
        arms=tuple(arm_scores),
        negative_control=planted,
        pair_replicates=500,
    )
    label_array = np.array(labels)
    reports = []
    for arm in arm_scores:
        report = raw["arms"][arm.name]
        scores = np.array([-1.0 if p is None else p for p in arm.probabilities])
        x, y = _curve(label_array, scores)
        report["curve"] = {"false_alarm": x, "detection": y}
        report["short"] = _short(arm.name)
        report["spend_usd"] = spend_by_arm.get(arm.name, 0.0)
        reports.append(report)

    record: dict[str, Any] = {
        "status": "complete",
        "population_size": raw["population_size"],
        "seeds": raw["seeds"],
        "labels": {
            "provenance": provenance,
            "path": "docs/evidence/fragments/decision-reading-lifts-sn-quality/description-reading-labels.json",
            "positives": sum(labels),
            "negatives": len(labels) - sum(labels),
            "sample": sample_report,
            "excluded": excluded,
            "text_basis": (
                "the committed blind-sheet text each label was a verdict on, "
                "cited per item and digested below; not the live catalog prose"
            ),
            "drift_against_live": text_drift(chosen, sheets, records),
            "sheet_sha256": {
                path: digest(ROOT / path) for path in sorted(set(citations.values()))
            },
        },
        "negative_control": raw["negative_control"],
        "negative_control_note": (
            "The harness control is a planted label set whose provenance names an arm; "
            "its refusal is recorded under negative_control. The reader-level control "
            "that this node's done-when states is negative_control_by_arm."
        ),
        "arms": reports,
        "paired_differences": raw["paired_differences"],
        "spend": {
            "total_usd": float(sum(spend_by_arm.values())),
            "ceiling_usd": SPEND_CEILING_USD,
            "per_arm": spend_by_arm,
        },
        "refusals": raw["refusals"],
        "bootstrap_seed": raw["bootstrap_seed"],
        "models": list(args.models),
        "baseline_arm": BASELINE,
        "rules_version": str(
            __import__("yaml").safe_load(RULES_FILE.read_text()).get("version")
        ),
        "snapshot": {
            "path": str(SNAPSHOT),
            "sha256": SNAPSHOT_SHA256,
            "names": len(records),
        },
    }
    record["negative_control_by_arm"] = {
        arm: separation(true_by_arm[arm], swapped_by_arm[arm]) for arm in true_by_arm
    }
    best = max(
        (r for r in reports if r["arm"] != BASELINE), key=lambda r: r["area"]["value"]
    )
    record["best_reader"] = {"arm": best["arm"], "area": best["area"]}
    live_hashes: set[str] = set()
    if not args.skip_live:
        record["live"] = asyncio.run(
            read_live(best["arm"], records, best["pooled"]["threshold"])
        )
        live_hashes = {
            state_hash({"record": _row_text(records[name])}) for name in records
        }

    # Spend is attributed from the receipt cache by the states this measurement
    # actually used, so a resumed run reports the same figure as a fresh one and
    # receipts left by an earlier population are not counted.
    used = {
        (model, state_hash(state))
        for model in args.models
        for state in (*true_states, *swapped_states)
    }
    used |= {(best["arm"], value) for value in live_hashes}
    spend_by_arm = {BASELINE: 0.0}
    for model in args.models:
        spend_by_arm[model] = sum(
            float(row.get("usd") or 0.0)
            for key, row in RECEIPTS.rows.items()
            if key[0] == model and key in used
        )
    record["spend"] = {
        "per_arm": spend_by_arm,
        "total_usd": float(sum(spend_by_arm.values())),
        "live_usd": float(
            sum(
                float(RECEIPTS.rows[(best["arm"], value)].get("usd") or 0.0)
                for value in live_hashes
                if (best["arm"], value) in RECEIPTS.rows
            )
        ),
        "ceiling_usd": SPEND_CEILING_USD,
        "basis": "receipt rows for the states this measurement used, live pass included",
    }
    for report in reports:
        report["spend_usd"] = spend_by_arm[report["arm"]]

    for key, path in (
        ("suite_gate", args.suite_log),
        ("record_test", args.record_test_log),
    ):
        gate = read_gate_log(path)
        if gate:
            record[key] = gate

    write_json(
        FRAGMENTS / "description-reading-labels.json",
        [
            {
                "name": item["name"],
                "label": item["label"],
                "kind": item["kind"],
                "rotation": rotation_of(item["name"]),
                "provenance": item["provenance"],
            }
            for item in chosen
        ],
    )
    record["figure"] = render_figure(
        record,
        ROOT
        / "docs/figures/decision-reading-lifts-sn-quality/decision-reading-lifts-sn-quality-s3/description-reading.svg",
    )
    write_json(FRAGMENTS / "description-reading.json", record)
    (FRAGMENTS / "decision-reading-lifts-sn-quality-s3.html").write_text(
        render_html(record)
    )
    print(
        json.dumps(
            {
                "status": record["status"],
                "population": record["population_size"],
                "areas": {r["arm"]: r["area"]["value"] for r in reports},
                "separated": {
                    a: c["separated"]
                    for a, c in record["negative_control_by_arm"].items()
                },
                "spend_usd": record["spend"]["total_usd"],
                "live": {
                    k: v
                    for k, v in (record.get("live") or {}).items()
                    if k in ("read", "flagged", "by_kind")
                },
                "figure": record["figure"]["path"],
            },
            indent=1,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
