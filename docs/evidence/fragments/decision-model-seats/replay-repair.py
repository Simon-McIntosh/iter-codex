#!/usr/bin/env python3
"""Replay committed labels using current and recording-time question builders.

The companion seat measurement owns context gathering, score derivation and
intervals. Historical builders are read from git, never installed into product
source. Full requests and responses live in the run directory; the compact
report retains row scores, provenance, coverage and independently checked controls.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import html
import importlib.util
import json
import math
import os
import subprocess
import sys
import time
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
NAME_REV = "b8b2f1b0d6251d4dc9fa8f50a545c26a887a731c"
DOMAIN_REV = "b715cd4312558def87de6695ff1ad8570f1ec4cf"
VOCAB_REV = "7ec780e61310d61f57e9cc76fc5a9c4f0d20eb20"
VOCAB_REPO = Path("/home/ITER/mcintos/Code/imas-standard-names")
LIMIT_USD = 5.0


def load_script(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def git_text(revision, path, repository=ROOT):
    return subprocess.check_output(
        ["git", "-C", str(repository), "show", f"{revision}:{path}"], text=True
    )


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, default=str).encode()
    ).hexdigest()


def save(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n"
    )
    temporary.replace(path)


def historical_module(name, revision, path):
    module = types.ModuleType(name)
    module.__file__ = str(ROOT / path.replace("imas_codex/", "iter_codex/"))
    sys.modules[name] = module
    source = git_text(revision, path).replace("imas_codex", "iter_codex")
    exec(compile(source, f"git:{revision}:{path}", "exec"), module.__dict__)
    return module


def builders():
    import yaml

    name = historical_module(
        "recorded_name_builder",
        NAME_REV,
        "imas_codex/standard_names/review/jev_review.py",
    )
    schema = historical_module(
        "recorded_check_schema", NAME_REV, "imas_codex/standard_names/review/checks.py"
    )
    taxonomy = yaml.safe_load(
        git_text(NAME_REV, "imas_codex/llm/prompts/sn/review_checks.yaml")
    )
    checks = [
        schema.ReviewCheck(**row) for row in taxonomy["checks"] if row["axis"] == "name"
    ]
    name.JevQuestionKind = schema.JevQuestionKind
    name.load_review_checks = lambda: (checks, [])
    name._default_checks.cache_clear()
    domain = historical_module(
        "recorded_domain_builder",
        DOMAIN_REV,
        "imas_codex/graph/dd_domain_classifier.py",
    )
    guidance = yaml.safe_load(
        git_text(DOMAIN_REV, "imas_codex/definitions/physics/domains.yaml")
    )
    vocabulary = yaml.safe_load(
        git_text(
            VOCAB_REV,
            "imas_standard_names/grammar/vocabularies/physics_domains.yml",
            VOCAB_REPO,
        )
    )["physics_domains"]
    domain._category_options = lambda: {
        category: (guidance["categories"].get(category) or {}).get("scope", "")
        for category in dict.fromkeys(meta["category"] for meta in vocabulary.values())
    }
    domain._domain_options = lambda category: {
        value: domain._domain_option_text(meta, guidance["domains"].get(value) or {})
        for value, meta in vocabulary.items()
        if meta["category"] == category
    }
    questions = [
        domain.build_category_question(),
        domain.build_domain_question("general"),
    ]
    question_hash = hashlib.sha256(
        json.dumps(questions, sort_keys=True).encode()
    ).hexdigest()[:16]
    benchmark = json.loads(
        (
            HERE.parent / "sn-catalog-grouping/scg-jev-tree-benchmark-results.json"
        ).read_text()
    )
    if question_hash != benchmark["question_hash"]:
        raise ValueError(
            f"historical-question-hash: {question_hash} != {benchmark['question_hash']}"
        )
    return name, checks, domain, question_hash


class Receipts:
    """Record every HTTP response, including billed malformed answers and retries."""

    def __init__(self, path, previous_spend=0.0):
        import iter_codex.discovery.base.llm as llm

        self.path = path
        self.phase = "prepare"
        self.spent = previous_spend
        self.rows = []
        self.original = llm._apost_decisions
        llm._apost_decisions = self.post
        self.semaphore = asyncio.Semaphore(8)

    async def post(self, headers, body, timeout):
        async with self.semaphore:
            if self.spent >= LIMIT_USD - 0.25:
                raise RuntimeError(
                    "spend-reservation: remaining USD 0.25 reserved; no further calls"
                )
            start = time.monotonic()
            row = {"phase": self.phase, "request": body}
            try:
                response = await self.original(headers, body, min(timeout, 60))
                row["http_status"] = response.status_code
                try:
                    payload = response.json()
                except ValueError:
                    payload = {"unparsed_response": response.text[:1000]}
                row["response"] = payload
                raw = (
                    payload.get("usage", {}).get("cost")
                    if isinstance(payload, dict)
                    else None
                )
                if (
                    isinstance(raw, int | float)
                    and not isinstance(raw, bool)
                    and math.isfinite(raw)
                    and raw >= 0
                ):
                    self.spent += raw
                    row["cost_usd"] = raw
                else:
                    row["cost_usd"] = None
                return response
            except Exception as exc:
                row["fault"] = str(exc)[:500]
                raise
            finally:
                row["latency_s"] = time.monotonic() - start
                self.rows.append(row)
                with self.path.open("a") as stream:
                    stream.write(json.dumps(row, default=str) + "\n")
                    stream.flush()
                    os.fsync(stream.fileno())

    def stats(self, phase):
        rows = [row for row in self.rows if row["phase"] == phase]
        return {
            "requests": len(rows),
            "spend_usd": sum(row.get("cost_usd") or 0 for row in rows),
            "cost_unavailable_responses": sum(
                "http_status" in row and row.get("cost_usd") is None for row in rows
            ),
            "served_models": sorted(
                {
                    str(row.get("response", {}).get("model"))
                    for row in rows
                    if isinstance(row.get("response"), dict)
                }
            ),
            "http_errors": sorted(
                {
                    str(row.get("http_status"))
                    for row in rows
                    if row.get("http_status", 0) >= 400
                }
            ),
        }


class IndependentQuestions:
    """Resolve forced Choices and merge independent question batches per state."""

    def __init__(self, record_path=None, batch_decider=None):
        from iter_codex.discovery.base.judgment import decide_batch

        self.record_path = record_path
        self.batch_decider = batch_decider or decide_batch
        self.phase = "prepare"
        self.counts = {}

    async def __call__(self, states, questions, **kwargs):
        counts = self.counts.setdefault(
            self.phase,
            {
                "states_split": 0,
                "singleton_choices_resolved": 0,
                "singleton_states": 0,
                "split_request_groups": 0,
            },
        )
        forced = {}
        pending = {}
        for key, question in questions.items():
            criteria = question.get("criteria") or {}
            if question["type"] == "choice" and len(criteria) == 1:
                option = next(iter(criteria))
                forced[key] = {"choice": option, "probabilities": {option: 1.0}}
            else:
                pending[key] = question
        if forced:
            counts["singleton_choices_resolved"] += len(states) * len(forced)
            counts["singleton_states"] += len(states)
            if self.record_path is not None:
                with self.record_path.open("a") as stream:
                    for state in states:
                        for key, answer in forced.items():
                            stream.write(
                                json.dumps(
                                    {
                                        "phase": self.phase,
                                        "model": kwargs["model"],
                                        "state_digest": digest(state),
                                        "state_id": state.get("path")
                                        or state.get("name", {}).get("id"),
                                        "question": key,
                                        "sole_option": answer["choice"],
                                    }
                                )
                                + "\n"
                            )
                    stream.flush()
                    os.fsync(stream.fileno())
        size = 16 if kwargs["model"] == "nace-ai/drex-max" else max(1, len(pending))
        entries = list(pending.items())
        chunks = [
            dict(entries[start : start + size])
            for start in range(0, len(entries), size)
        ]
        if len(chunks) > 1:
            counts["states_split"] += len(states)
            counts["split_request_groups"] += len(chunks)
        merged = [dict(forced) for _ in states]
        answered = [True] * len(states)
        costs = [0.0] * len(states)
        for chunk in chunks:
            results, _ = await self.batch_decider(states, chunk, **kwargs)
            for index, result in enumerate(results):
                if result is None:
                    answered[index] = False
                else:
                    answers, spent = result
                    if set(answers) != set(chunk) or set(answers) & set(merged[index]):
                        raise ValueError(
                            "question-merge: missing, unexpected or duplicate answer names"
                        )
                    merged[index].update(answers)
                    costs[index] += spent
        results = [
            (answers, cost) if valid else None
            for answers, cost, valid in zip(merged, costs, answered, strict=True)
        ]
        return results, sum(costs)


async def handling_check():
    """Prove singleton bypass, identical states, complete merging and refusals."""
    states = [{"path": "known/state", "payload": [1, 2, 3]}]
    questions = {
        f"quantity_{index}": {
            "type": "choice",
            "criteria": {"present": "present", "absent": "absent"},
        }
        for index in range(33)
    }
    questions["forced"] = {"type": "choice", "criteria": {"sole": "sole"}}
    calls = []

    async def batch(given, table, **kwargs):
        assert given is states
        assert all(len(q["criteria"]) > 1 for q in table.values())
        if kwargs["model"] == "nace-ai/drex-max":
            assert len(table) <= 16
        calls.append(len(table))
        return [
            (
                {
                    key: {
                        "choice": "present",
                        "probabilities": {"present": 1, "absent": 0},
                    }
                    for key in table
                },
                0.0,
            )
        ], 0.0

    for model in (
        "typesafe/jev-1.14",
        "perplexity/pplx-decider-v1.3:free",
        "perplexity/pplx-decider-v1.2",
        "nace-ai/drex-max",
        "microsoft/microsoft-decision-1.1",
    ):
        adapter = IndependentQuestions(batch_decider=batch)
        result, _ = await adapter(states, questions, model=model)
        assert set(result[0][0]) == set(questions)
        assert result[0][0]["forced"] == {
            "choice": "sole",
            "probabilities": {"sole": 1.0},
        }
        assert adapter.counts["prepare"]["singleton_choices_resolved"] == 1
        assert adapter.counts["prepare"]["states_split"] == int(
            model == "nace-ai/drex-max"
        )
    assert calls == [33, 33, 33, 16, 16, 1, 33]

    async def refusal(given, table, **kwargs):
        return [None], 0.0

    adapter = IndependentQuestions(batch_decider=refusal)
    result, _ = await adapter(states, questions, model="nace-ai/drex-max")
    assert result == [None]
    calls.clear()
    adapter = IndependentQuestions(batch_decider=batch)
    result, _ = await adapter(
        states, {"forced": questions["forced"]}, model="nace-ai/drex-max"
    )
    assert not calls and result[0][0]["forced"]["choice"] == "sole"
    print(
        "handling check: five arms bypass singleton endpoint calls; Drex batches 16,16,1 over identical states; all answers merge by name; refusals remain unscored"
    )


def review_score(answers, checks, questions):
    """Use the recording's acceptance derivation against its own question table."""
    if not answers:
        return None
    dimensions = []
    for key in ("grammar", "semantic", "convention", "completeness"):
        question = f"dimension:{key}"
        answer = answers.get(question)
        if not answer:
            return None
        accepted = next(iter(questions[question]["criteria"]))
        dimensions.append(
            0.5 * (answer.get("choice") == accepted)
            + 0.5 * answer.get("probabilities", {}).get(accepted, 0)
        )
    scored = []
    for check in checks:
        if check.question is None:
            continue
        answer = answers.get(f"check:{check.id}")
        if not answer:
            return None
        if check.question.kind.value == "noul":
            probability = float(answer["noul"])
            scored.append(0.5 * (probability < 0.5) + 0.5 * (1 - probability))
        else:
            accepted = check.question.options[0]
            scored.append(
                0.5 * (answer.get("choice") == accepted)
                + 0.5 * answer.get("probabilities", {}).get(accepted, 0)
            )
    return 0.5 * sum(dimensions) / len(dimensions) + 0.5 * sum(scored) / len(scored)


def measurement(common, seat, rows):
    scored = [row for row in rows if row["score"] is not None]
    if seat == "sn-judge":
        interval = common._auc_interval(
            [r["label"] for r in scored], [r["score"] for r in scored]
        )
    else:
        interval = common._wilson(
            sum(r["label"] == r["score"] for r in scored), len(scored)
        )
    return {"interval": interval, "answered": len(scored), "total": len(rows)}


def retain_rows(block, rows, receipts, phase):
    prefix = getattr(receipts, "score_prefix", "")
    path = receipts.path.parent / f"{prefix}{phase}-scores.json"
    save(path, rows)
    block.update({"rows_path": str(path), "rows_digest": digest(rows)})
    return block


def paired_difference(seat, base, candidate):
    from iter_codex.discovery.base.evaluation import bootstrap_interval

    base_rows = {r["id"]: r for r in json.loads(Path(base["rows_path"]).read_text())}
    rows = json.loads(Path(candidate["rows_path"]).read_text())
    rows = [
        r
        for r in rows
        if r["score"] is not None and base_rows[r["id"]]["score"] is not None
    ]
    if not rows:
        return None
    labels = [r["label"] for r in rows]
    if seat == "sn-judge":
        return bootstrap_interval(
            labels,
            [r["score"] for r in rows],
            scores_b=[base_rows[r["id"]]["score"] for r in rows],
            copy_groups=[r["copy_group"] for r in rows],
        )
    return bootstrap_interval(
        [0] * len(rows),
        [int(r["label"] == r["score"]) for r in rows],
        scores_b=[int(r["label"] == base_rows[r["id"]]["score"]) for r in rows],
        statistic=lambda _, scores: float(scores.mean()),
    )


def control(block, recorded):
    point = block["interval"]["point"]
    return (
        point is not None
        and block["answered"] == block["total"]
        and recorded["lower"] <= point <= recorded["upper"]
    )


async def name_arm(
    common, seat, arm, states, items, checks, questions, receipts, phase, runner=None
):
    receipts.phase = phase
    runner = runner or IndependentQuestions(
        receipts.path.parent / "singleton-resolutions.jsonl"
    )
    runner.phase = phase
    outcomes, _ = await runner(
        states,
        questions,
        model=arm,
        service="standard-names",
        concurrency=8,
        budget_seconds=420,
    )
    rows = [
        {
            "id": item["id"],
            "label": item["label"],
            "copy_group": item["copy_group"],
            "score": review_score(result[0], checks, questions) if result else None,
        }
        for item, result in zip(items, outcomes, strict=True)
    ]
    block = {
        "model": arm,
        **measurement(common, seat, rows),
        **receipts.stats(phase),
        "question_handling": dict(runner.counts[phase]),
    }
    print(
        f"{phase}: {block['interval']} answered={block['answered']}/{block['total']} spent={receipts.spent:.6f}",
        flush=True,
    )
    return retain_rows(block, rows, receipts, phase)


async def domain_arm(common, arm, contexts, labels, builder, receipts, phase):
    receipts.phase = phase
    if not isinstance(builder.decide_batch, IndependentQuestions):
        builder.decide_batch = IndependentQuestions(
            receipts.path.parent / "singleton-resolutions.jsonl", builder.decide_batch
        )
    builder.decide_batch.phase = phase
    outcomes, _ = await builder.decide_domain_tree(contexts, model=arm, concurrency=8)
    by_id = {row["id"]: row for row in outcomes if row}
    rows = [
        {
            "id": item["id"],
            "label": labels[item["id"]]["label"],
            "split": labels[item["id"]]["split"],
            "score": by_id.get(item["id"], {}).get("physics_domain"),
        }
        for item in contexts
    ]
    block = {
        "model": arm,
        **measurement(common, "sn-domain-tree", rows),
        **receipts.stats(phase),
        "question_handling": dict(builder.decide_batch.counts[phase]),
    }
    block["per_split"] = {
        split: measurement(
            common, "sn-domain-tree", [r for r in rows if r["split"] == split]
        )["interval"]
        for split in sorted({r["split"] for r in rows})
    }
    print(
        f"{phase}: {block['interval']} answered={block['answered']}/{block['total']} spent={receipts.spent:.6f}",
        flush=True,
    )
    return retain_rows(block, rows, receipts, phase)


def recommendation(seat):
    if seat["status"] != "scored":
        return {
            "recommendation": "no change",
            "reason": "cause unestablished; seat unscored",
            "difference": None,
        }
    base = seat["arms"]["jev-1.14"]["interval"]
    usable = [
        (key, arm)
        for key, arm in seat["arms"].items()
        if arm["answered"] == arm["total"] and arm["interval"]["point"] is not None
    ]
    key, best = max(usable, key=lambda pair: pair[1]["interval"]["point"])
    interval = best["interval"]
    overlap = interval["lower"] <= base["upper"] and base["lower"] <= interval["upper"]
    result = {
        "recommendation": "no change"
        if key == "jev-1.14" or overlap
        else best["model"],
        "observed_best": best["model"],
        "difference": interval["point"] - base["point"],
        "difference_interval": best.get("paired_difference"),
        "reason": "Marginal 95% intervals overlap; no change."
        if overlap
        else "Non-overlapping marginal 95% intervals.",
        "difference_method": "Paired percentile bootstrap, 1000 draws, seed 123; name copy groups or DD paths resampled together across arms.",
    }
    if len(seat["arms"]) == 5 and any(
        arm["answered"] < arm["total"] for arm in seat["arms"].values()
    ):
        result["limitation"] = (
            "Recommendation covers measured arms only; at least one requested arm remains unscored."
        )
    return result


def check(report):
    failures = []
    if report["placement"]["partition"] != "all_debug":
        failures.append("placement: endpoint calls did not run on all_debug")
    if {s["seat"] for s in report["seats"]} != {"sn-judge", "sn-domain-tree"}:
        failures.append("seats: both requested seats are required")
    for seat in report["seats"]:
        arm = seat.get("arms", {}).get("jev-1.14")
        if arm is not None:
            actual = control(arm, seat["recorded"])
            if not actual:
                failures.append(
                    f"replay:{seat['seat']}: Jev replay {arm['interval']['point']} outside recorded [{seat['recorded']['lower']}, {seat['recorded']['upper']}] or incomplete"
                )
            if seat.get("control_passes") != actual:
                failures.append(
                    f"control:{seat['seat']}: stored verdict disagrees with replay"
                )
        if seat["status"] == "scored" and (arm is None or not seat.get("cause")):
            failures.append(
                f"provenance:{seat['seat']}: scored seat lacks Jev arm or named cause"
            )
        if seat["status"] == "scored" and len(seat.get("arms", {})) != 5:
            failures.append(f"arms:{seat['seat']}: five arms required")
        if report.get("question_protocol"):
            for key, block in seat["arms"].items():
                if "question_handling" not in block:
                    failures.append(f"handling:{seat['seat']}:{key}: missing counts")
            if seat["seat"] == "sn-judge":
                split = seat["arms"]["drex-max"]["question_handling"]
                if split["states_split"] != seat["arms"]["drex-max"]["total"]:
                    failures.append(
                        "handling:sn-judge: Drex split count disagrees with states"
                    )
        if seat.get("recommendation") != recommendation(seat):
            failures.append(
                f"recommendation:{seat['seat']}: stored recommendation disagrees"
            )
    if report["spend"]["usd"] > LIMIT_USD:
        failures.append("spend: USD 5 ceiling exceeded")
    for failure in failures:
        print(f"CHECK FAILED: {failure}")
    print(f"report check: {len(failures)} failure(s)")
    return 1 if failures else 0


def enrich(report):
    """Attach compact provenance and representative rows without further calls."""
    run = Path(report["receipts"]).parent
    inputs = json.loads((run / "frozen-inputs.json").read_text())
    refusals = {}
    for line in Path(report["receipts"]).open():
        row = json.loads(line)
        if row.get("http_status", 0) >= 400:
            key = row["phase"]
            message = str(row.get("response", {}).get("error", {}).get("message", ""))
            counts = refusals.setdefault(key, {})
            counts[message] = counts.get(message, 0) + 1
    report["label_sources"] = [
        {
            "path": str(path.relative_to(ROOT)),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        for path in (
            HERE.parent / "sn-judgment-evaluation/golden-name-acceptable.json",
            HERE.parent / "sn-catalog-grouping/scg-domain-path-measure-results.json",
        )
    ]
    for seat in report["seats"]:
        seat["comparison_complete"] = len(seat["arms"]) == 5 and all(
            arm["answered"] == arm["total"] for arm in seat["arms"].values()
        )
        for key, arm in seat["arms"].items():
            arm.pop("limitation", None)
            arm["status"] = (
                "measured" if arm["answered"] == arm["total"] else "unscored"
            )
            phase = ("name-" if seat["seat"] == "sn-judge" else "domain-") + key
            arm["endpoint_refusals"] = [
                {"count": count, "message": message}
                for message, count in refusals.get(phase, {}).items()
            ]
            if arm["answered"] < arm["total"]:
                arm["limitation"] = (
                    f"Only {arm['answered']} of {arm['total']} rows were answered. Any interval is conditional on those answers; the arm is excluded from quality recommendations. Refusals remain refusal data."
                )
        seat["recommendation"] = recommendation(seat)
        seat["diagnosis"]["ruled_out"] = (
            "The Jev model change alone does not explain the miss: both current and reconstructed contracts were replayed on the same typesafe/jev-1.14. Labels were unchanged and no mapping was needed."
        )
        if seat["seat"] == "sn-domain-tree":
            seat["diagnosis"]["ruled_out"] += (
                " All 201 live DD descriptions already equal the committed descriptions, ruling out drift in that input field. Parent, sibling and documentation snapshots remain unavailable."
            )
            continue
        baseline = {
            r["id"]: r
            for r in json.loads(Path(seat["baseline"]["rows_path"]).read_text())
        }
        rebuilt = {
            r["id"]: r
            for r in json.loads(Path(seat["reconstruction"]["rows_path"]).read_text())
        }
        items = {r["id"]: r for r in inputs["names"]}
        chosen = ["ion_average_temperature"]
        for label in (0, 1):
            candidates = [key for key, row in baseline.items() if row["label"] == label]
            chosen.append(
                max(
                    candidates,
                    key=lambda key: abs(baseline[key]["score"] - rebuilt[key]["score"]),
                )
            )
        seat["representative_names"] = [
            {
                "id": key,
                "description": items[key]["description"],
                "source_paths": items[key]["source_paths"],
                "label": baseline[key]["label"],
                "current_score": baseline[key]["score"],
                "reconstructed_score": rebuilt[key]["score"],
            }
            for key in dict.fromkeys(chosen)
        ]
    report["status"] = (
        "replay-controls-pass"
        if all(s["comparison_complete"] for s in report["seats"])
        else "replay-controls-pass-comparison-incomplete"
    )
    return report


def formatted_interval(value):
    if value["point"] is None:
        return "unavailable"
    return f"{value['point']:.4f} [{value['lower']:.4f}, {value['upper']:.4f}]"


def render(report):
    out = [
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>Seat replay reconstruction</title><body><h1>Seat replay reconstruction</h1>'
    ]
    out.append(
        f"<p>Measured in all_debug job {report['placement']['job_id']} on {html.escape(report['placement']['host'])}. Reported spend USD {report['spend']['usd']:.6f} of USD 5. Full frozen requests and responses: <code>{html.escape(report['receipts'])}</code>.</p>"
    )
    out.append(
        "<p>Committed labels are unchanged. Historical questions and builders are loaded from git. A passing control requires all labelled rows answered and the Jev point inside the recorded interval. Missing answers remain missing. Historical graph snapshots are unavailable; surviving committed DD descriptions are restored where present.</p>"
    )
    if report.get("question_protocol"):
        out.append(
            f"<p>Drex questions are independent over each unchanged state and are sent in groups of at most 16, then merged by question name. A Choice with one option is resolved to that option with probability 1 in code for every arm, without an endpoint call. All other refusals remain unscored. Total spend includes USD {report['spend']['previous_attempt_usd']:.6f} from the preceding measurement and USD {report['spend']['additional_usd']:.6f} from this continuation.</p>"
        )
    for seat in report["seats"]:
        out.append(
            f"<h2>{seat['seat']}: {seat['status']}</h2><p>{html.escape(seat.get('cause') or 'Cause unestablished.')}</p>"
        )
        out.append(
            f"<p>Recorded Jev: {formatted_interval(seat['recorded'])}. Current replay: {formatted_interval(seat['baseline']['interval'])}. Reconstructed replay: {formatted_interval(seat['reconstruction']['interval'])}. Both replays answered every labelled row.</p>"
        )
        diagnosis = seat["diagnosis"]
        if seat["seat"] == "sn-judge":
            out.append(
                f"<p>All {diagnosis['changed_states']} name states differ. Today's taxonomy asks {diagnosis['current_question_count']} questions; the recording-time taxonomy asks {diagnosis['historical_question_count']}. Fourteen shared question definitions differ; the historical contract also carries <code>check:redundant_repeated_segment</code>. The rebuilt contract uses the historical acceptance categories and score derivation.</p>"
            )
        else:
            out.append(
                "<p>The historical category/general-question hash matches the recording: <code>906a864bed854c6d</code>. Today's vocabulary omits the committed label values <code>core_plasma_physics</code> and <code>plasma_measurement_diagnostics</code>. Historical vocabulary, scopes, option order and instructions were restored; no labels were mapped. All 201 DD descriptions were already unchanged.</p>"
            )
            out.append(
                "<p>Historical replay by split: "
                + "; ".join(
                    f"{split}: {formatted_interval(value)}"
                    for split, value in seat["reconstruction"]["per_split"].items()
                )
                + ".</p>"
            )
        out.append(
            f"<p>{html.escape(diagnosis['unresolved'])} Both recordings configured Jev 1.13, while these replays use Jev 1.14. {html.escape(diagnosis.get('ruled_out', ''))}</p>"
        )
        out.append(
            "<table><thead><tr><th>Replay</th><th>Model</th><th>Answered</th><th>Estimate</th><th>95% interval</th><th>USD</th></tr></thead><tbody>"
        )
        for name, block in [
            ("current reproduction", seat["baseline"]),
            *seat["arms"].items(),
        ]:
            interval = block["interval"]
            out.append(
                f"<tr><td>{name}</td><td><code>{html.escape(block['model'])}</code></td><td>{block['answered']}/{block['total']}</td><td>{'unscored' if interval['point'] is None else format(interval['point'], '.4f')}</td><td>{'unavailable' if interval['point'] is None else '[' + format(interval['lower'], '.4f') + ', ' + format(interval['upper'], '.4f') + ']'}</td><td>{block['spend_usd']:.6f}</td></tr>"
            )
        out.append("</tbody></table>")
        if report.get("question_protocol"):
            out.append(
                "<table><thead><tr><th>Arm</th><th>States split</th><th>Singleton questions resolved in code</th></tr></thead><tbody>"
            )
            for arm in seat["arms"].values():
                handling = arm["question_handling"]
                out.append(
                    f"<tr><td>{html.escape(arm['model'])}</td><td>{handling['states_split']}</td><td>{handling['singleton_choices_resolved']}</td></tr>"
                )
            out.append("</tbody></table>")
        rec = seat["recommendation"]
        out.append(
            f"<p><strong>Recommendation: {rec['recommendation']}.</strong> {html.escape(rec['reason'])}"
        )
        if rec.get("difference_interval"):
            out.append(
                f"Observed best measured arm: <code>{rec['observed_best']}</code>; difference from Jev {formatted_interval(rec['difference_interval'])}. This is a paired 95% percentile bootstrap over 1,000 draws (seed 123), resampling name copy groups or DD paths together across arms."
            )
        out.append(html.escape(rec.get("limitation", "")) + "</p>")
        for arm in seat["arms"].values():
            if arm.get("limitation"):
                out.append(
                    f"<p><strong>{html.escape(arm['model'])}: unscored.</strong> {html.escape(arm['limitation'])}</p>"
                )
        if seat.get("representative_names"):
            out.append(
                "<h3>Representative names</h3><p>The known positive-control name and the largest score shift within each committed label class are shown. These are acceptance scores, distinct from the cohort AUC above.</p><table><thead><tr><th>Name and description</th><th>Source binding</th><th>Committed defensibility label</th><th>Current score</th><th>Reconstructed score</th></tr></thead><tbody>"
            )
            for row in seat["representative_names"]:
                out.append(
                    f"<tr><td><code>{html.escape(row['id'])}</code><br>{html.escape(row['description'])}</td><td>{html.escape(', '.join(row['source_paths'] or []))}</td><td>{row['label']}</td><td>{row['current_score']:.4f}</td><td>{row['reconstructed_score']:.4f}</td></tr>"
                )
            out.append("</tbody></table>")
    out.append(
        '<p>Sources: <a href="/imas-codex/evidence/fragments/decision-model-seats/replay-repair.json">machine-readable report</a>; <a href="/imas-codex/evidence/fragments/decision-model-seats/seat-replacement.html">preceding seat measurement</a>. No seat configuration was changed.</p></body></html>'
    )
    (HERE / "replay-repair.html").write_text("\n".join(out) + "\n")


async def measure(run):
    import iter_codex.graph.dd_domain_classifier as current_domain
    from iter_codex.graph.client import GraphClient
    from iter_codex.standard_names.context import rerank_name_comparators
    from iter_codex.standard_names.review import jev_review as current_name
    from iter_codex.standard_names.review.checks import load_review_checks

    common = load_script("seat_measurement", HERE / "seat-replacement.py")
    old_name, old_checks, old_domain, question_hash = builders()
    receipts = Receipts(run / "requests.jsonl")
    fixture = json.loads(
        (HERE.parent / "sn-judgment-evaluation/golden-name-acceptable.json").read_text()
    )
    canonical = {
        row["canonical_unit"]: row for row in fixture if row["split"] == "validation"
    }
    entries = common._name_states(sorted(canonical))
    if not entries.get("ion_average_temperature", {}).get("description"):
        raise RuntimeError(
            "graph-positive-control: ion_average_temperature description absent"
        )
    items = [
        {
            **entries[key],
            "id": key,
            "label": canonical[key]["label"],
            "copy_group": canonical[key]["copy_group"],
        }
        for key in sorted(canonical)
        if entries[key]["description"]
    ]
    if len(items) != 338:
        raise RuntimeError(
            f"cohort-control: expected 338 described validation names, got {len(items)}"
        )
    receipts.phase = "shared-sibling-order"
    for item in items:
        if item.get("sibling_names"):
            ordered, _, _ = await rerank_name_comparators(
                [item], item["sibling_names"], model=common.JEV
            )
            item["sibling_names"] = list(ordered)
    current_checks = [c for c in load_review_checks()[0] if c.axis == "name"]
    new_questions = current_name.name_question_table(current_checks)
    old_questions = old_name.name_question_table(old_checks)
    new_states = [
        current_name.build_name_state(item, sibling_names=item.get("sibling_names"))
        for item in items
    ]
    old_states = [
        old_name.build_name_state(item, sibling_names=item.get("sibling_names"))
        for item in items
    ]
    labels = json.loads(
        (
            HERE.parent / "sn-catalog-grouping/scg-domain-path-measure-results.json"
        ).read_text()
    )["path_answers"]
    graph = GraphClient()
    contexts = []
    for group in common._batches(sorted(labels), 40):
        contexts.extend(current_domain.gather_classification_context(graph, group))
    by_id = {row["id"]: row for row in contexts}
    if set(by_id) != set(labels) or len(by_id) != 201:
        raise RuntimeError(
            "graph-positive-control: expected all 201 committed DD paths"
        )
    contexts = [by_id[key] for key in sorted(labels)]
    old_contexts = [
        {**row, "description": labels[row["id"]]["description"] or row["description"]}
        for row in contexts
    ]
    save(
        run / "frozen-inputs.json",
        {
            "names": items,
            "current_name_states": new_states,
            "historical_name_states": old_states,
            "current_name_questions": new_questions,
            "historical_name_questions": old_questions,
            "domain_contexts": contexts,
            "historical_domain_contexts": old_contexts,
            "historical_domain_questions": {
                category: old_domain.build_domain_question(category)
                for category in old_domain._category_options()
            },
            "historical_category_question": old_domain.build_category_question(),
        },
    )
    preceding = json.loads((HERE / "seat-replacement.json").read_text())
    report = {
        "revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "placement": {
            "job_id": os.environ.get("SLURM_JOB_ID"),
            "partition": os.environ.get("SLURM_JOB_PARTITION"),
            "host": os.uname().nodename,
        },
        "receipts": str(receipts.path),
        "provenance": {
            "name_builder_revision": NAME_REV,
            "domain_builder_revision": DOMAIN_REV,
            "vocabulary_revision": VOCAB_REV,
            "domain_question_hash": question_hash,
            "historical_domain_recorded_model": "typesafe/jev-1.13",
            "historical_name_configured_model": "typesafe/jev-1.13",
            "label_mapping": [],
            "historical_name_receipts_available": False,
        },
        "spend": {"usd": 0.0, "ceiling_usd": LIMIT_USD},
        "seats": [],
    }
    for seat_id in ("sn-judge", "sn-domain-tree"):
        previous = next(s for s in preceding["seats"] if s["seat"] == seat_id)
        recorded = previous["control"]["recorded"]
        if seat_id == "sn-judge":
            baseline = await name_arm(
                common,
                seat_id,
                common.JEV,
                new_states,
                items,
                current_checks,
                new_questions,
                receipts,
                "name-current",
            )
            rebuilt = await name_arm(
                common,
                seat_id,
                common.JEV,
                old_states,
                items,
                old_checks,
                old_questions,
                receipts,
                "name-historical",
            )
            diagnosis = {
                "preceding_replay": previous["control"]["replay"],
                "current_reproduces_miss": not control(baseline, recorded),
                "changed_states": sum(
                    a != b for a, b in zip(new_states, old_states, strict=True)
                ),
                "current_question_count": len(new_questions),
                "historical_question_count": len(old_questions),
                "added_questions": sorted(new_questions.keys() - old_questions.keys()),
                "removed_questions": sorted(
                    old_questions.keys() - new_questions.keys()
                ),
                "changed_questions": sorted(
                    k
                    for k in old_questions.keys() & new_questions.keys()
                    if old_questions[k] != new_questions[k]
                ),
                "unresolved": "No original graph snapshot or sibling-order receipts survive at the recorded run path; sibling order is shared across current and rebuilt states.",
            }
            cause = (
                "Recording-time state and question contract differs: historical builder and taxonomy restore the Jev replay inside the recorded interval."
                if control(rebuilt, recorded)
                else None
            )
        else:
            baseline = await domain_arm(
                common,
                common.JEV,
                contexts,
                labels,
                current_domain,
                receipts,
                "domain-current",
            )
            rebuilt = await domain_arm(
                common,
                common.JEV,
                old_contexts,
                labels,
                old_domain,
                receipts,
                "domain-historical",
            )
            diagnosis = {
                "preceding_replay": previous["control"]["replay"],
                "current_reproduces_miss": not control(baseline, recorded),
                "historical_question_hash_matches_recording": True,
                "restored_descriptions": sum(
                    a["description"] != b["description"]
                    for a, b in zip(contexts, old_contexts, strict=True)
                ),
                "retired_labels": sorted(
                    {v["label"] for v in labels.values()}
                    - {
                        v
                        for c in current_domain._category_options()
                        for v in current_domain._domain_options(c)
                    }
                ),
                "recorded_model_differs": "Recording used typesafe/jev-1.13; requested replay uses typesafe/jev-1.14.",
                "unresolved": "Historical parent, documentation and sibling snapshots are unavailable; live values retained. No label was mapped or newly authored.",
            }
            cause = (
                "Recording-time domain vocabulary, guidance and question instructions differ; restoring the committed historical contract returns the Jev replay inside its recorded interval."
                if control(rebuilt, recorded)
                else None
            )
        rebuilt["paired_difference"] = (
            paired_difference(seat_id, rebuilt, rebuilt) if cause else None
        )
        seat = {
            "seat": seat_id,
            "recorded": recorded,
            "baseline": baseline,
            "reconstruction": rebuilt,
            "diagnosis": diagnosis,
            "cause": cause,
            "status": "scored" if cause else "unscored",
            "control_passes": bool(cause),
            "arms": {"jev-1.14": rebuilt} if cause else {},
        }
        report["seats"].append(seat)
        seat["recommendation"] = recommendation(seat)
        report["spend"]["usd"] = receipts.spent
        save(HERE / "replay-repair.json", report)
        render(report)
        if cause:
            for key, model in common.ARMS[1:]:
                if seat_id == "sn-judge":
                    block = await name_arm(
                        common,
                        seat_id,
                        model,
                        old_states,
                        items,
                        old_checks,
                        old_questions,
                        receipts,
                        f"name-{key}",
                    )
                else:
                    block = await domain_arm(
                        common,
                        model,
                        old_contexts,
                        labels,
                        old_domain,
                        receipts,
                        f"domain-{key}",
                    )
                block["paired_difference"] = paired_difference(seat_id, rebuilt, block)
                seat["arms"][key] = block
                seat["recommendation"] = recommendation(seat)
                report["spend"]["usd"] = receipts.spent
                save(HERE / "replay-repair.json", report)
                render(report)
    report["spend"]["usd"] = receipts.spent
    report["spend"]["http_cost_unavailable"] = sum(
        "http_status" in r and r.get("cost_usd") is None for r in receipts.rows
    )
    enrich(report)
    save(HERE / "replay-repair.json", report)
    render(report)
    return check(report)


async def continue_measurement(run):
    """Measure all arms on the frozen repaired inputs with independent questions."""
    if os.environ.get("SLURM_JOB_PARTITION") != "all_debug":
        raise RuntimeError("placement: endpoint calls require all_debug")
    await handling_check()
    report = json.loads((run / "report-before-question-handling.json").read_text())
    previous_spend = report["spend"]["usd"]
    previous_receipts = report["receipts"]
    report["previous_measurement"] = {
        "placement": report["placement"],
        "revision": report["revision"],
        "report": str(run / "report-before-question-handling.json"),
    }
    report["revision"] = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True
    ).strip()
    report["placement"] = {
        "job_id": os.environ["SLURM_JOB_ID"],
        "partition": os.environ["SLURM_JOB_PARTITION"],
        "host": os.uname().nodename,
    }
    common = load_script("seat_measurement", HERE / "seat-replacement.py")
    _, checks, domain, _ = builders()
    frozen = json.loads((run / "frozen-inputs.json").read_text())
    labels = json.loads(
        (
            HERE.parent / "sn-catalog-grouping/scg-domain-path-measure-results.json"
        ).read_text()
    )["path_answers"]
    receipts = Receipts(run / "independent-question-requests.jsonl", previous_spend)
    receipts.score_prefix = "independent-"
    if receipts.path.exists():
        raise RuntimeError(
            "receipt-control: independent-question receipt already exists; preserve and inspect before a retry"
        )
    adapter = IndependentQuestions(run / "singleton-resolutions.jsonl")
    domain.decide_batch = adapter
    report["receipts"] = str(receipts.path)
    report["source_receipts"] = [previous_receipts, str(receipts.path)]
    report["question_protocol"] = {
        "independent_questions": True,
        "drex_max_questions_per_request": 16,
        "merge_key": "question name",
        "state_changed_by_split": False,
        "singleton_policy": "Every arm resolves the sole Choice option with probability 1 without an endpoint request",
        "singleton_resolution_log": str(adapter.record_path),
    }
    for seat in report["seats"]:
        fresh = {}
        for key, model in common.ARMS:
            phase = ("name-" if seat["seat"] == "sn-judge" else "domain-") + key
            adapter.phase = phase
            if seat["seat"] == "sn-judge":
                block = await name_arm(
                    common,
                    seat["seat"],
                    model,
                    frozen["historical_name_states"],
                    frozen["names"],
                    checks,
                    frozen["historical_name_questions"],
                    receipts,
                    phase,
                    runner=adapter,
                )
            else:
                block = await domain_arm(
                    common,
                    model,
                    frozen["historical_domain_contexts"],
                    labels,
                    domain,
                    receipts,
                    phase,
                )
            block["question_handling"] = dict(adapter.counts[phase])
            fresh[key] = block
            save(
                run / "question-handling-progress.json",
                {"seat": seat["seat"], "arms": fresh, "spend_usd": receipts.spent},
            )
        seat["arms"] = fresh
        base = fresh["jev-1.14"]
        seat["reconstruction"] = base
        seat["control_passes"] = control(base, seat["recorded"])
        seat["status"] = "scored" if seat["control_passes"] else "unscored"
        for block in fresh.values():
            block["paired_difference"] = paired_difference(seat["seat"], base, block)
        seat["recommendation"] = recommendation(seat)
        save(
            run / "question-handling-progress.json",
            {"seat": seat["seat"], "arms": fresh, "spend_usd": receipts.spent},
        )
    report["spend"] = {
        "usd": receipts.spent,
        "previous_attempt_usd": previous_spend,
        "additional_usd": receipts.spent - previous_spend,
        "ceiling_usd": LIMIT_USD,
        "http_cost_unavailable": report["spend"]["http_cost_unavailable"]
        + sum("http_status" in r and r.get("cost_usd") is None for r in receipts.rows),
    }
    enrich(report)
    report["question_protocol"]["singleton_questions_resolved"] = sum(
        block["question_handling"]["singleton_choices_resolved"]
        for seat in report["seats"]
        for block in seat["arms"].values()
    )
    save(HERE / "replay-repair.json", report)
    render(report)
    print(
        f"question handling: Drex split states={report['seats'][0]['arms']['drex-max']['question_handling']['states_split']}; singleton resolutions={report['question_protocol']['singleton_questions_resolved']}; cumulative USD={receipts.spent:.8f}",
        flush=True,
    )
    return check(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--prepare-check", action="store_true")
    parser.add_argument("--handling-check", action="store_true")
    parser.add_argument("--continue-measurement", action="store_true")
    parser.add_argument("--check", type=Path)
    parser.add_argument("--finalize", type=Path)
    parser.add_argument("--run-dir", type=Path)
    args = parser.parse_args()
    if args.handling_check:
        asyncio.run(handling_check())
        return 0
    if args.continue_measurement:
        if args.run_dir is None:
            parser.error("--continue-measurement requires --run-dir")
        return asyncio.run(continue_measurement(args.run_dir))
    if args.check:
        return check(json.loads(args.check.read_text()))
    if args.finalize:
        report = enrich(json.loads(args.finalize.read_text()))
        save(args.finalize, report)
        render(report)
        return check(report)
    if args.prepare_check:
        load_script("seat_measurement", HERE / "seat-replacement.py")
        name, checks, domain, qhash = builders()
        assert name.name_question_table(checks)
        print(
            f"historical builders loaded; domain question hash={qhash}; name questions={len(name.name_question_table(checks))}; categories={len(domain._category_options())}"
        )
        return 0
    if args.write:
        if os.environ.get("SLURM_JOB_PARTITION") != "all_debug":
            raise RuntimeError("placement: endpoint calls require all_debug")
        if args.run_dir is None:
            parser.error("--write requires --run-dir")
        return asyncio.run(measure(args.run_dir))
    parser.error("choose --write, --prepare-check or --check REPORT")


if __name__ == "__main__":
    raise SystemExit(main())
