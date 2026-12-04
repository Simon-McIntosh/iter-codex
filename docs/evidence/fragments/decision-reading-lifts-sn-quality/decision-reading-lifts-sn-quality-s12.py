"""Compare the name review cascade's semantic judgment with the measured reader.

Both forms are scored on the same 300 adjudicated reference names from the
final name holdout.  The reader's probabilities and its fixed threshold are
its committed holdout score; the cascade's probabilities are its own calibrated
name-review score, produced here for the same names.

The comparison is recall at a matched false-alarm rate, with the cascade's
matching threshold fitted on one fold and tested on the others.

Usage:
    python decision-reading-lifts-sn-quality-s12.py measure
    python decision-reading-lifts-sn-quality-s12.py figure
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
NODE = "decision-reading-lifts-sn-quality-s12"
HOLDOUT = HERE / "final-holdout"
PACKET = HOLDOUT / "holdout-packet.json"
LABELS = HOLDOUT / "reference-labels.json"
SCORE = HOLDOUT / "final-holdout-score.json"
VALIDATION = (
    ROOT
    / "docs/evidence/fragments/sn-review-through-jev/srtj-jev-vs-panel-operating-point.json"
)
THRESHOLDS = ROOT / "iter_codex/standard_names/review/cascade_thresholds.json"
RECORD = HERE / f"{NODE}.json"
CASCADE_CACHE = HERE / f"{NODE}-cascade-judgments.json"
FIGURE = ROOT / f"docs/figures/decision-reading-lifts-sn-quality/{NODE}"

FOLD_SEEDS = (20261206, 20261207, 20261208)
BOOTSTRAP_SEED = 20261208
REPLICATES = 10000
# The false-alarm budget rule the shared harness uses: maximise detections
# subject to false alarms at or below the calibration fold's reader rate.
CASCADE_ARM = "cascade-name-review"
READER_ARM = "measured-reader-whole-rule"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fold(name: str) -> int:
    digest = hashlib.sha256(f"{NODE}:fold:{name}".encode()).hexdigest()
    return int(digest, 16) % len(FOLD_SEEDS)


def _wilson(count: int, total: int) -> list[float] | None:
    if not total:
        return None
    from iter_codex.standard_names.benchmark import wilson_interval

    lower, upper = wilson_interval(count, total)
    return [float(lower), float(upper)]


def _rate(count: int, total: int) -> dict:
    return {
        "count": int(count),
        "total": int(total),
        "rate": (count / total) if total else None,
        "wilson_95": _wilson(count, total),
    }


def _matched_threshold(labels, flags, scores) -> float | None:
    """Largest cascade break-probability threshold whose fold FAR <= the
    reader's fold FAR, maximising detections; ties go to fewer false alarms.

    ``labels`` is 1 for a break.  ``flags`` is the reader's fold flags.
    """
    conforms = [i for i, label in enumerate(labels) if label == 0]
    false_alarms = sum(1 for i in conforms if flags[i])
    budget = false_alarms
    candidates = [math.nextafter(1.0, math.inf)] + sorted(
        {float(score) for score in scores}, reverse=True
    )
    choices: list[tuple[int, int, float]] = []
    for threshold in candidates:
        cascade_flags = [score >= threshold for score in scores]
        alarms = sum(1 for i in conforms if cascade_flags[i])
        if alarms <= budget:
            detected = sum(
                1 for i, label in enumerate(labels) if label == 1 and cascade_flags[i]
            )
            choices.append((detected, -alarms, threshold))
    if not choices:
        return None
    return float(max(choices)[2])


def _rates(labels, flags) -> dict:
    positives = [i for i, label in enumerate(labels) if label == 1]
    negatives = [i for i, label in enumerate(labels) if label == 0]
    return {
        "recall": _rate(sum(1 for i in positives if flags[i]), len(positives)),
        "specificity": _rate(sum(1 for i in negatives if not flags[i]), len(negatives)),
        "false_alarm": _rate(sum(1 for i in negatives if flags[i]), len(negatives)),
    }


def _area(labels, scores) -> dict:
    from iter_codex.discovery.base.evaluation import roc_auc

    if any(score is None for score in scores):
        refusals = sum(1 for score in scores if score is None)
        return {"value": None, "refusals": refusals}
    return {"value": float(roc_auc(labels, [float(score) for score in scores]))}


def _matched_comparison(inputs, arm_break) -> dict:
    """Score one arm against the reader at a matched false-alarm rate.

    Each rotation fits the arm's threshold on one fold so that its false-alarm
    count does not exceed the reader's on that fold, then tests on the other
    two.  The three test folds are pooled, and the paired recall difference is
    bootstrapped over the pooled names.
    """
    from iter_codex.discovery.base.evaluation import bootstrap_interval

    labels = inputs["labels"]
    reader_flags = inputs["reader_flags"]
    folds = inputs["folds"]
    if any(value is None for value in arm_break):
        raise SystemExit("the arm refused a holdout name")

    rotations = []
    reader_pooled = []
    arm_pooled = []
    pooled_index: list[int] = []
    for fold, seed in enumerate(FOLD_SEEDS):
        calibration = [i for i, value in enumerate(folds) if value == fold]
        testing = [i for i, value in enumerate(folds) if value != fold]
        threshold = _matched_threshold(
            [labels[i] for i in calibration],
            [reader_flags[i] for i in calibration],
            [float(arm_break[i]) for i in calibration],
        )
        test_labels = [labels[i] for i in testing]
        test_reader = [reader_flags[i] for i in testing]
        test_arm = [float(arm_break[i]) >= threshold for i in testing]
        reader_rates = _rates(test_labels, test_reader)
        arm_rates = _rates(test_labels, test_arm)
        rotations.append(
            {
                "calibration_seed": seed,
                "calibration_n": len(calibration),
                "test_n": len(testing),
                "arm_matched_threshold": threshold,
                "reader": reader_rates,
                "arm": arm_rates,
                "recall_difference": (
                    None
                    if reader_rates["recall"]["rate"] is None
                    or arm_rates["recall"]["rate"] is None
                    else reader_rates["recall"]["rate"] - arm_rates["recall"]["rate"]
                ),
            }
        )
        reader_pooled.extend(test_reader)
        arm_pooled.extend(test_arm)
        pooled_index.extend(testing)

    def recall(labels_in, flags_in):
        positives = labels_in == 1
        total = int(positives.sum())
        return float(flags_in[positives].sum()) / total if total else float("nan")

    pooled_labels = [labels[i] for i in pooled_index]
    paired = bootstrap_interval(
        pooled_labels,
        [float(flag) for flag in reader_pooled],
        scores_b=[float(flag) for flag in arm_pooled],
        statistic=recall,
        n_resamples=REPLICATES,
        seed=BOOTSTRAP_SEED,
    )
    return {
        "unit": "names; each rotation fixes the arm threshold on one fold and "
        "tests the other two; the three rotations are pooled",
        "reader_threshold": inputs["reader_threshold"],
        "rotations": rotations,
        "pooled": {
            "reader": _rates(pooled_labels, reader_pooled),
            "arm": _rates(pooled_labels, arm_pooled),
            "recall_difference": {
                "point": paired["point"],
                "interval_95": [paired["lower"], paired["upper"]],
                "n_resamples": paired["n_resamples"],
                "seed": paired["seed"],
            },
        },
    }


def negative_control() -> dict:
    """Replay the cascade's current form on its stored validation population."""
    stored = json.loads(VALIDATION.read_text())
    columns = stored["paired_item_columns"]
    rows = [
        dict(zip(columns, row, strict=True)) for row in stored["paired_items"]["name"]
    ]
    validation = [row for row in rows if row["split"] == "validation"]
    cutoff = json.loads(THRESHOLDS.read_text())["name"]["accept_threshold"]
    acceptable = [row for row in validation if row["golden_label"] == 1]
    defective = [row for row in validation if row["golden_label"] == 0]
    refused_defective = sum(1 for row in defective if row["jev_score"] < cutoff)
    refused_acceptable = sum(1 for row in acceptable if row["jev_score"] < cutoff)
    record = {
        "population": {
            "path": str(VALIDATION.relative_to(ROOT)),
            "sha256": _sha256(VALIDATION),
            "axis": "name",
            "split": "validation",
            "n": len(validation),
        },
        "cascade_accept_threshold": cutoff,
        "reproduced": {
            "refine_recall": _rate(refused_defective, len(defective)),
            "false_refine_rate": _rate(refused_acceptable, len(acceptable)),
        },
        "expected": {
            "refine_recall": [98, 156],
            "false_refine_rate": [21, 103],
        },
    }
    record["matches"] = (refused_defective, len(defective)) == (98, 156) and (
        refused_acceptable,
        len(acceptable),
    ) == (21, 103)
    if not record["matches"]:
        raise SystemExit(
            "negative control failed: replay does not reproduce 98/156 and 21/103"
        )
    return record


SOURCE_CONTEXT_FIELDS = (
    "source_bindings",
    "dd_source_docs",
    "dd_parent_contexts",
    "sibling_fields",
    "hybrid_neighbours",
    "related_neighbours",
    "clusters",
    "cocos_label",
    "ancestor_context",
    "version_history",
)


def _cohort_items(names: list[str]) -> tuple[list[dict], dict]:
    """Build the review item exactly as the name-review worker builds it.

    The cascade's judgment reads a rich item: the graph row, its exact source
    bindings, the DD documents those bindings resolve to and their enclosing
    statements, the neighbouring fields and the version history.  A packet row
    carrying only a definition is not that item, and judging it measures a
    different question.  So the item is built through the production code
    itself -- the cohort query ``campaign_pricing`` uses, then the review
    worker's own ``_enrich_name_review_items`` -- rather than restated here.
    """
    from iter_codex.graph.client import GraphClient
    from iter_codex.settings import get_dd_version
    from iter_codex.standard_names.campaign_pricing import _COHORT_RETURN
    from iter_codex.standard_names.worker_tasks.worker_review_names import (
        _enrich_name_review_items,
    )

    query = "UNWIND $names AS name MATCH (sn:StandardName {id: name}) " + _COHORT_RETURN
    with GraphClient() as gc:
        rows = {row["id"]: dict(row) for row in gc.query(query, names=names)}
    missing = [name for name in names if name not in rows]
    if missing:
        raise SystemExit(
            f"the graph does not carry {len(missing)} of the {len(names)} names: "
            + ", ".join(missing[:5])
        )
    items = [rows[name] for name in names]
    fallback_version = get_dd_version()
    unpinned = 0
    for item in items:
        for binding in item.get("source_bindings") or []:
            if binding.get("source_type") != "dd":
                continue
            if not str(binding.get("dd_version") or "").strip():
                binding["dd_version"] = fallback_version
                unpinned += 1
    _enrich_name_review_items(items)
    context = {
        "pipeline": (
            "the name-review worker's own item: the campaign_pricing cohort "
            "query and _enrich_name_review_items"
        ),
        "fields_observed": {
            field: sum(1 for item in items if item.get(field))
            for field in SOURCE_CONTEXT_FIELDS
        },
        "items": len(items),
        "unpinned_bindings_given_the_configured_version": unpinned,
    }
    return items, context


def run_cascade() -> dict:
    """Judge every holdout name with the cascade's current semantic model."""
    import asyncio

    from iter_codex.standard_names.review.cascade import route_name, score_name_review
    from iter_codex.standard_names.review.jev_review import review_names

    packet = json.loads(PACKET.read_text())
    names = [row["name"] for row in packet]
    items, context = _cohort_items(names)

    seats = {}
    for model in ("typesafe/jev-1.14", "typesafe/jev-1.13"):
        review = asyncio.run(review_names(items, model=model, concurrency=8))
        spend = float(getattr(review, "cost", 0.0) or 0.0)
        records = {}
        for item, record in zip(items, review.items, strict=True):
            probability = score_name_review(record)
            route = route_name(record)
            categories = record.get("categories") or {}
            semantic = categories.get("semantic") or {}
            accepted = (semantic.get("probabilities") or {}).get("unambiguous")
            records[item["id"]] = {
                "name": item["id"],
                "accept_probability": probability,
                "break_probability": (
                    None if probability is None else 1.0 - float(probability)
                ),
                "route": route.route,
                "decision_score": route.decision_score,
                "semantic_score": route.scores.get("semantic"),
                "semantic_unambiguous_probability": (
                    None if accepted is None else float(accepted)
                ),
                "failed_checks": list(route.failed_checks),
                "answered": bool(record.get("answered")),
            }
        seats[model] = {"spend_usd": spend, "names": records}
    return {
        "source_context": context,
        "primary_seat": "typesafe/jev-1.14",
        "seats": seats,
    }


def _load_inputs():
    packet = json.loads(PACKET.read_text())
    labels = json.loads(LABELS.read_text())
    score = json.loads(SCORE.read_text())
    reference = {row["name"]: row["label"] for row in labels["labels"]}
    reader_arm = score["arms"]["perplexity/pplx-decider-v1.2"]
    reader = {row["name"]: row["probability"] for row in reader_arm["probabilities"]}
    names = [row["name"] for row in packet]
    folds = [_fold(name) for name in names]
    return {
        "names": names,
        "labels": [1 if reference[name] == "breaks_a_rule" else 0 for name in names],
        "folds": folds,
        "reader": [reader[name] for name in names],
        "reader_flags": [
            reader[name] >= float(reader_arm["threshold"]) for name in names
        ],
        "reader_threshold": float(reader_arm["threshold"]),
        "reader_model": reader_arm["model"],
        "labels_doc": labels,
        "score_doc": score,
    }


def measure() -> None:
    from iter_codex.standard_names import reader_measurement as harness

    control = negative_control()

    if CASCADE_CACHE.exists():
        cascade = json.loads(CASCADE_CACHE.read_text())
    else:
        cascade = run_cascade()
        CASCADE_CACHE.write_text(json.dumps(cascade, indent=1) + "\n")

    inputs = _load_inputs()
    names = inputs["names"]
    labels = inputs["labels"]
    reader = inputs["reader"]
    reader_flags = inputs["reader_flags"]
    reader_threshold = inputs["reader_threshold"]

    primary_seat = cascade["primary_seat"]
    per_name = cascade["seats"][primary_seat]["names"]
    cascade_break = [float(per_name[name]["break_probability"]) for name in names]
    semantic_break = [
        (
            None
            if per_name[name]["semantic_unambiguous_probability"] is None
            else 1.0 - float(per_name[name]["semantic_unambiguous_probability"])
        )
        for name in names
    ]
    if any(value is None for value in cascade_break):
        raise SystemExit("the cascade refused a holdout name")
    cascade_accept_cutoff = json.loads(THRESHOLDS.read_text())["name"][
        "accept_threshold"
    ]

    matched = _matched_comparison(inputs, cascade_break)
    semantic_matched = _matched_comparison(inputs, semantic_break)

    # Both arms at their own shipped thresholds, with no threshold fitted
    # here.  The two false-alarm rates are close but not equal, so this is a
    # robustness check on the fitted comparison, not a matched one.
    cascade_deployed = [
        per_name[name]["accept_probability"] < cascade_accept_cutoff for name in names
    ]
    from iter_codex.discovery.base.evaluation import bootstrap_interval

    def _recall(labels_in, flags_in):
        positives = labels_in == 1
        total = int(positives.sum())
        return float(flags_in[positives].sum()) / total if total else float("nan")

    deployed_paired = bootstrap_interval(
        labels,
        [float(flag) for flag in reader_flags],
        scores_b=[float(flag) for flag in cascade_deployed],
        statistic=_recall,
        n_resamples=REPLICATES,
        seed=BOOTSTRAP_SEED,
    )
    deployed_comparison = {
        "unit": "names, both arms at their own shipped thresholds; no threshold fitted",
        "reader": _rates(labels, reader_flags),
        "cascade": _rates(labels, cascade_deployed),
        "recall_difference": {
            "point": deployed_paired["point"],
            "interval_95": [deployed_paired["lower"], deployed_paired["upper"]],
            "n_resamples": deployed_paired["n_resamples"],
            "seed": deployed_paired["seed"],
        },
    }

    # --- threshold-free area and area paired difference -------------------
    population = harness.Population(
        names=tuple(names),
        seeds=tuple(FOLD_SEEDS[fold] for fold in inputs["folds"]),
    )
    question = harness.QuestionForm(
        kind="one-whole-rule-name-question",
        text=(
            "Judge the name against the whole standard-name rule set: does the "
            "name break any rule?"
        ),
        asked=False,
    )
    label_set = harness.LabelSet(
        labels=tuple(labels),
        provenance=(
            "final name holdout adjudicated reference labels: two blind readers "
            "agreed on 272/300 (kappa 0.760), 28 disagreements adjudicated by "
            "the coordinating session at rules 3.6 before any reader verdict"
        ),
    )
    control_labels = harness.LabelSet(
        labels=tuple(1 - label for label in labels),
        provenance=f"planted shuffle produced by arm {CASCADE_ARM}",
    )
    arms = (
        harness.ArmScores(
            name=CASCADE_ARM,
            probabilities=tuple(cascade_break),
            spend_usd=float(cascade["seats"][primary_seat]["spend_usd"]),
            served_models=(primary_seat,),
        ),
        harness.ArmScores(
            name=READER_ARM,
            probabilities=tuple(reader),
            spend_usd=0.0,
            served_models=(inputs["reader_model"],),
        ),
    )
    harness_record = harness.measure(
        population=population,
        question=question,
        labels=label_set,
        arms=arms,
        negative_control=control_labels,
        bootstrap_seed=BOOTSTRAP_SEED,
        replicates=REPLICATES,
        pair_replicates=REPLICATES,
    )

    record = {
        "node": NODE,
        "plan": "decision-reading-lifts-sn-quality",
        "status": "complete",
        "labelled_set": {
            "source": "final name holdout adjudicated reference labels",
            "path": str(LABELS.relative_to(ROOT)),
            "sha256": _sha256(LABELS),
            "packet": str(PACKET.relative_to(ROOT)),
            "packet_sha256": _sha256(PACKET),
            "n": len(names),
            "breaks": sum(labels),
            "conforms": len(labels) - sum(labels),
            "agreement": inputs["labels_doc"]["agreement"],
            "readers": inputs["labels_doc"]["readers"],
        },
        "arms": {
            CASCADE_ARM: {
                "seat_model": primary_seat,
                "accept_threshold": cascade_accept_cutoff,
                "deployed_operating_point": _rates(
                    labels,
                    [
                        per_name[name]["accept_probability"] < cascade_accept_cutoff
                        for name in names
                    ],
                ),
                "spend_usd": float(cascade["seats"][primary_seat]["spend_usd"]),
                "refusals": sum(value is None for value in cascade_break),
                "source_context": cascade.get("source_context"),
                "other_seats": {
                    model: {
                        "spend_usd": float(seat["spend_usd"]),
                        "deployed_operating_point": _rates(
                            labels,
                            [
                                seat["names"][name]["accept_probability"]
                                < cascade_accept_cutoff
                                for name in names
                            ],
                        ),
                    }
                    for model, seat in cascade["seats"].items()
                    if model != primary_seat
                },
            },
            READER_ARM: {
                "seat_model": inputs["reader_model"],
                "threshold": reader_threshold,
                "operating_point_on_holdout": _rates(labels, reader_flags),
                "spend_usd": 0.0,
                "refusals": sum(value is None for value in reader),
                "spend_note": "the probabilities are §1's committed record; no call made here",
            },
        },
        "negative_control": control,
        "comparison": {
            "primary": matched,
            "semantic_dimension": semantic_matched,
            "at_shipped_cutoffs": deployed_comparison,
            "area": harness_record,
        },
        "per_name": [
            {
                "name": name,
                "label": "breaks_a_rule" if labels[i] == 1 else "conforms",
                "fold_seed": FOLD_SEEDS[inputs["folds"][i]],
                "cascade_break_probability": cascade_break[i],
                "cascade_semantic_break_probability": semantic_break[i],
                "cascade_route": per_name[name]["route"],
                "cascade_failed_checks": per_name[name]["failed_checks"],
                "reader_break_probability": reader[i],
                "reader_flag": reader_flags[i],
            }
            for i, name in enumerate(names)
        ],
        "design": {
            "fold_seeds": list(FOLD_SEEDS),
            "fold_assignment": "sha256(f'{NODE}:fold:{name}') mod 3",
            "bootstrap_seed": BOOTSTRAP_SEED,
            "replicates": REPLICATES,
            "reader_threshold_source": "§1 final-holdout-score.json arm threshold",
            "cascade_thresholds_source": str(THRESHOLDS.relative_to(ROOT)),
            "cascade_thresholds_sha256": _sha256(THRESHOLDS),
        },
        "figure": {
            "svg": f"/imas-codex/figures/decision-reading-lifts-sn-quality/{NODE}/operating-points.svg",
        },
    }
    record["decision"] = _decide(record)
    RECORD.write_text(json.dumps(record, indent=2) + "\n")
    print(f"wrote {RECORD}")
    print(json.dumps(record["decision"], indent=1))


def _decide(record: dict) -> dict:
    difference = record["comparison"]["primary"]["pooled"]["recall_difference"]
    interval = difference["interval_95"]
    point = difference["point"]
    excluded = interval[0] > 0 or interval[1] < 0
    favours_reader = point is not None and point > 0 and excluded
    return {
        "adopt_reader": bool(favours_reader),
        "rule": "change the cascade only if the paired recall difference at a "
        "matched false-alarm rate has a 95% interval excluding zero in the "
        "reader's favour",
        "paired_difference": point,
        "interval_95": interval,
        "excludes_zero": bool(excluded),
        "favours_reader": bool(favours_reader),
        "refusal_coverage": {
            "cascade_refusals": record["arms"][CASCADE_ARM]["refusals"],
            "reader_refusals": record["arms"][READER_ARM]["refusals"],
            "population": record["labelled_set"]["n"],
        },
        "spend_usd": record["arms"][CASCADE_ARM]["spend_usd"]
        + record["arms"][READER_ARM]["spend_usd"],
        "spend_note": "the cascade arm's spend on the deployed seat plus the "
        "reader's zero here; the diagnostic second seat is reported under "
        "arms.cascade.other_seats",
        "semantic_dimension": _decision_for(record["comparison"]["semantic_dimension"]),
        "at_shipped_cutoffs": _decision_for(record["comparison"]["at_shipped_cutoffs"]),
    }


def _decision_for(comparison: dict) -> dict:
    difference = (
        comparison.get("pooled", {}).get(
            "recall_difference", comparison.get("recall_difference")
        )
        or {}
    )
    interval = difference.get("interval_95")
    point = difference.get("point")
    excluded = bool(interval and (interval[0] > 0 or interval[1] < 0))
    return {
        "paired_difference": point,
        "interval_95": interval,
        "excludes_zero": excluded,
        "favours_reader": bool(excluded and point is not None and point > 0),
    }


def _roc_points(labels: list[int], scores: list[float]):
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    positives = sum(labels)
    negatives = len(labels) - positives
    fpr = [0.0]
    tpr = [0.0]
    tp = fp = 0
    for index in order:
        if labels[index] == 1:
            tp += 1
        else:
            fp += 1
        fpr.append(fp / negatives)
        tpr.append(tp / positives)
    return fpr, tpr


def figure() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from iter_codex.plotting.style import (
        CANVAS,
        REFERENCE,
        SUBJECT,
        save_figure,
        use_style,
    )

    record = json.loads(RECORD.read_text())
    rows = record["per_name"]
    labels = [1 if row["label"] == "breaks_a_rule" else 0 for row in rows]
    reader = [float(row["reader_break_probability"]) for row in rows]
    cascade = [float(row["cascade_break_probability"]) for row in rows]
    cutoff = float(record["arms"][CASCADE_ARM]["accept_threshold"])

    use_style()
    fig, axes = plt.subplots(1, 3, figsize=CANVAS, width_ratios=(1.0, 1.0, 1.25))

    # Panel 1 -- threshold-free separation.
    ax = axes[0]
    scored = record["comparison"]["area"]["arms"]
    for scores, colour, dash, name, area in (
        (reader, SUBJECT, "-", "reader", scored[READER_ARM]["area"]["value"]),
        (cascade, "black", "--", "cascade", scored[CASCADE_ARM]["area"]["value"]),
    ):
        fpr, tpr = _roc_points(labels, scores)
        ax.plot(
            fpr,
            tpr,
            color=colour,
            linestyle=dash,
            linewidth=3.0 if name == "reader" else 2.6,
            zorder=3 if name == "reader" else 2,
            label=f"{name}  {area:.3f}",
        )
    ax.plot([0, 1], [0, 1], color=REFERENCE, linestyle=":", linewidth=1.2, zorder=1)
    ax.set_xlabel("false-alarm rate")
    ax.set_ylabel("recall")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=2,
        fontsize=12,
        handlelength=2.4,
        columnspacing=1.6,
        borderaxespad=0.0,
    )

    # Panel 2 -- recall at the matched false-alarm rate, with its interval.
    ax = axes[1]
    arms = (
        (
            "reader",
            record["comparison"]["primary"]["pooled"]["reader"],
            SUBJECT,
            "-",
            "o",
        ),
        (
            "cascade",
            record["comparison"]["primary"]["pooled"]["arm"],
            "black",
            "--",
            "s",
        ),
        (
            "cascade semantic",
            record["comparison"]["semantic_dimension"]["pooled"]["arm"],
            REFERENCE,
            "-",
            "^",
        ),
    )
    positions = {"reader": 2.0, "cascade": 1.0, "cascade semantic": 0.0}
    for name, rates, colour, dash, marker in arms:
        recall = rates["recall"]
        y = positions[name]
        low, high = recall["wilson_95"]
        ax.plot([low, high], [y, y], color=colour, linestyle=dash, linewidth=2.4)
        ax.plot(
            [recall["rate"]],
            [y],
            marker=marker,
            color=colour,
            markersize=9,
            markerfacecolor=colour if colour != "black" else "white",
            zorder=3,
        )
    ax.set_yticks([positions[name] for name, *_ in arms])
    ax.set_yticklabels(
        [
            f"{name}  {rates['recall']['count']}/{rates['recall']['total']}"
            for name, rates, *_ in arms
        ]
    )
    ax.set_xlabel("recall at the matched false-alarm rate")
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlim(0, 1.0)
    ax.set_ylim(-0.6, 2.6)

    # Panel 3 -- the cascade score is near-uniform across both classes.
    ax = axes[2]
    for value, name, colour in (
        (1, "rule-breaking name", SUBJECT),
        (0, "conforming name", REFERENCE),
    ):
        xs = [reader[i] for i in range(len(rows)) if labels[i] == value]
        ys = [cascade[i] for i in range(len(rows)) if labels[i] == value]
        ax.scatter(
            xs,
            ys,
            s=26,
            color=colour,
            alpha=0.75,
            linewidths=0,
            zorder=3 if value == 1 else 2,
            label=name,
        )
    ax.axvline(
        float(record["arms"][READER_ARM]["threshold"]),
        color=REFERENCE,
        linestyle=":",
        linewidth=1.2,
    )
    ax.axhline(1.0 - cutoff, color=REFERENCE, linestyle="--", linewidth=1.2)
    ax.set_xlabel("reader break probability")
    ax.set_ylabel("cascade break probability")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, loc="upper right", fontsize=14, markerscale=1.4)

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    FIGURE.mkdir(parents=True, exist_ok=True)
    target = FIGURE / "operating-points.svg"
    receipt = save_figure(fig, target)
    print(json.dumps({"figure": str(target), "receipt": receipt}, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("measure", "figure"))
    args = parser.parse_args()
    if args.command == "measure":
        measure()
    else:
        figure()


if __name__ == "__main__":
    main()
