"""Measure family-consistency question candidates across decision models.

Three question shapes are compared over the same family corpus:

- ``member`` — one question per member per dimension: the probability that this
  member breaks the family. The family's probability is the largest member's.
- ``pair`` — one question per pair of members per dimension: the probability
  that the two differ. The family's probability is the largest pair's.
- ``family`` — one question per dimension: the probability that any member
  breaks the family. This is the shape the incumbent reader asks.

Every arm is asked over the identical state at the identical context level, so
a difference between arms is a difference between readers. Two reads are taken
of each configuration, so stability is measured rather than assumed.

Usage:
    python family-consistency-question-study.py --candidate member \
        --arms jev-1.14,pplx-decider-v1.3 --levels ids,grammar,unit_domain \
        --out family-consistency-study-member.json
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
CORPUS = HERE / "family-consistency-corpus.json"
LABELS = HERE.parent / "decision-reading-lifts-sn-quality/family-verdicts-labels.json"
PLANTED = HERE / "family-consistency-planted.json"
RECEIPTS = HERE / "family-consistency-study-receipts.jsonl"

ARMS = {
    "jev-1.14": "typesafe/jev-1.14",
    "pplx-decider-v1.3": "perplexity/pplx-decider-v1.3:free",
    "pplx-decider-v1.2": "perplexity/pplx-decider-v1.2",
    "drex-max": "nace-ai/drex-max",
    "microsoft-decision-1.14": "microsoft/microsoft-decision-1.1",
    "n-max": "nace-ai/n-max",
}
DIMENSIONS = ("quantity", "spelling", "template")


def _read_text(path: Path) -> str:
    return path.read_text()


def _corpus() -> dict:
    return json.loads(CORPUS.read_text())


def _labels() -> dict[str, dict[str, bool]]:
    return {
        item["family"]: {dimension: bool(item[dimension]) for dimension in DIMENSIONS}
        for item in json.loads(LABELS.read_text())["items"]
    }


def _planted_kinds(families: dict[str, dict]) -> list[dict]:
    """One sound family and one planted break of each kind, per selected family.

    The plants are made here, from the corpus, so every arm sees the same
    planted record and the kind of break is known:
    ``base`` replaces the first member with a member stating a different base
    quantity, ``unit`` changes the first member's unit dimension, ``template``
    rewrites the first member's definition opening.
    """

    selected = sorted({key.split(":", 1)[1] for key in json.loads(PLANTED.read_text())})
    planted = []
    for name in selected:
        record = families.get(name)
        if not record or len(record["members"]) < 2:
            continue
        members = record["members"]

        def variant(
            mutate, members=members, family=record["family"], domain=record["domain"]
        ) -> dict:
            copied = [dict(member) for member in members]
            mutate(copied)
            return {"family": family, "domain": domain, "members": copied}

        def break_base(copied):
            copied[0]["id"] = "radial_particle_flux"
            copied[0]["definition"] = (
                "Radial component of the particle flux through the last closed flux surface."
            )
            copied[0]["unit"] = "m^-2.s^-1"

        def break_unit(copied):
            copied[0]["unit"] = "kg.m.s^-1"

        def break_template(copied):
            opening = (copied[0].get("definition") or "").strip()
            copied[0]["definition"] = (
                "This quantity is defined as the value that "
                + (
                    opening[:1].lower() + opening[1:]
                    if opening
                    else "the member measures"
                )
                + " whenever it is evaluated."
            )

        planted.append(
            {
                "name": "sound:" + name,
                "kind": "sound",
                "record": variant(lambda c: None),
            }
        )
        planted.append(
            {
                "name": "plant-base:" + name,
                "kind": "base",
                "record": variant(break_base),
            }
        )
        planted.append(
            {
                "name": "plant-unit:" + name,
                "kind": "unit",
                "record": variant(break_unit),
            }
        )
        planted.append(
            {
                "name": "plant-template:" + name,
                "kind": "template",
                "record": variant(break_template),
            }
        )
    return planted


def _pair_questions(record: dict, level: str) -> dict[str, dict]:
    """One question per pair of members per dimension."""
    from iter_codex.standard_names import family_break_reading as fbr

    members = fbr.readable_members(record, level)
    rules = {
        "quantity": (
            "Do these two members measure the same base quantity? A break is a "
            "different physical quantity or a different unit dimension, not a "
            "different species, component, location, averaging, population, "
            "position, process, real or imaginary part, or normalization."
        ),
        "spelling": (
            "Do these two names follow one spelling construction? A break is a "
            "different word order for the shared part, an inserted or omitted "
            "connector, or two phrases for the same transported quantity. A "
            "qualifier value is free."
        ),
        "template": (
            "Are these two definitions built to one sentence template? A break "
            "is a different opening construction or a different sentence shape. "
            "Vocabulary and clause order after the opening are free."
        ),
    }
    questions: dict[str, dict] = {}
    for index, left in enumerate(members):
        for right in members[index + 1 :]:
            for dimension in DIMENSIONS:
                questions[f"{dimension}::{left}||{right}"] = {
                    "type": "noul",
                    "instructions": (
                        fbr.QUESTION_PREFIX
                        + rules[dimension]
                        + "\n\nFamily: "
                        + record["family"]
                        + f"\nFirst member: {left}\nSecond member: {right}"
                    ),
                }
    return questions


def _family_questions(record: dict, level: str) -> dict[str, dict]:
    """One question per dimension: does any member break the family?"""
    from iter_codex.standard_names import family_break_reading as fbr

    rules = {
        "quantity": fbr._RULES["quantity"],
        "spelling": fbr._RULES["spelling"],
        "template": fbr._RULES["template"],
    }
    return {
        dimension: {
            "type": "noul",
            "instructions": (
                fbr.QUESTION_PREFIX
                + "Answered for the whole family: return the probability that at "
                "least one member breaks the family on this dimension.\n\n"
                + rules[dimension]
                + "\n\nFamily: "
                + record["family"]
            ),
        }
        for dimension in DIMENSIONS
    }


def _chunks(items: list[str], size: int = 16) -> list[list[str]]:
    return [items[start : start + size] for start in range(0, len(items), size)]


def _receipts(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    rows = {}
    for line in path.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            rows[row["key"]] = row
    return rows


def _key(arm: str, candidate: str, level: str, name: str) -> str:
    return f"{arm}|{candidate}|{level}|{name}"


def _score(
    answers: dict[str, float], candidate: str, record: dict
) -> dict[str, float | None]:
    """The family's probability per dimension, from one configuration's answers."""
    values: dict[str, list[float]] = {dimension: [] for dimension in DIMENSIONS}
    for name, value in answers.items():
        dimension, _, rest = name.partition("::")
        if dimension in values and values[dimension] is not None:
            values[dimension].append(float(value))
    return {
        dimension: (max(found) if found else None)
        for dimension, found in values.items()
    }


def _run_one(
    arm: str,
    candidate: str,
    level: str,
    name: str,
    record: dict,
    question_sha: str,
) -> dict:
    from iter_codex.discovery.base.llm import call_decisions
    from iter_codex.standard_names import family_break_reading as fbr

    state = fbr.family_state(record, level)
    if candidate == "member":
        questions = fbr.member_questions(record, level)
    elif candidate == "pair":
        questions = _pair_questions(record, level)
    elif candidate == "family":
        questions = _family_questions(record, level)
    else:
        raise ValueError(f"unknown candidate {candidate!r}")
    if candidate == "member" and len(fbr.readable_members(record, level)) < 2:
        questions = {}
    if not questions:
        return {
            "key": _key(arm, candidate, level, name),
            "arm": arm,
            "candidate": candidate,
            "level": level,
            "name": name,
            "probabilities": {},
            "reads": [],
            "calls": 0,
            "cost_usd": 0.0,
            "question_sha256": question_sha,
        }
    reads: list[dict[str, float]] = []
    calls = 0
    usd = 0.0
    for _read in range(2):
        answers: dict[str, float] = {}
        for chunk in _chunks(sorted(questions)):
            try:
                got, cost = call_decisions(
                    ARMS[arm],
                    dict(state),
                    {item: questions[item] for item in chunk},
                    service="standard-names",
                )
            except Exception as exc:
                answers.setdefault("__error__", 0.0)
                answers[f"__error__:{type(exc).__name__}"] = 0.0
                continue
            calls += 1
            usd += float(cost or 0.0)
            for item, answer in got.items():
                value = answer.get("noul") if isinstance(answer, dict) else None
                if isinstance(value, int | float) and not isinstance(value, bool):
                    answers[item] = max(answers.get(item, 0.0), float(value))
        reads.append(answers)
    return {
        "key": _key(arm, candidate, level, name),
        "arm": arm,
        "candidate": candidate,
        "level": level,
        "name": name,
        "probabilities": _score(reads[0], candidate, record) if reads else {},
        "reads": reads,
        "calls": calls,
        "cost_usd": usd,
        "question_sha256": question_sha,
    }


def auc(scores: list[float], labels: list[int]) -> float | None:
    positives = [s for s, y in zip(scores, labels, strict=True) if y]
    negatives = [s for s, y in zip(scores, labels, strict=True) if not y]
    if not positives or not negatives:
        return None
    wins = 0.0
    for positive in positives:
        for negative in negatives:
            if positive > negative:
                wins += 1
            elif positive == negative:
                wins += 0.5
    return wins / (len(positives) * len(negatives))


def balanced_accuracy(scores: list[float], labels: list[int], bar: float) -> dict:
    recall = [s >= bar for s, y in zip(scores, labels, strict=True) if y]
    specificity = [s < bar for s, y in zip(scores, labels, strict=True) if not y]
    return {
        "bar": bar,
        "recall": sum(recall) / len(recall) if recall else None,
        "specificity": sum(specificity) / len(specificity) if specificity else None,
        "balanced_accuracy": (
            (sum(recall) / len(recall) + sum(specificity) / len(specificity)) / 2
            if recall and specificity
            else None
        ),
    }


def best_bar(scores: list[float], labels: list[int]) -> dict:
    candidates = sorted({0.05, *scores})
    best = None
    for bar in candidates:
        metrics = balanced_accuracy(scores, labels, bar)
        if metrics["balanced_accuracy"] is None:
            continue
        if best is None or metrics["balanced_accuracy"] > best["balanced_accuracy"]:
            best = metrics
    return best or {"bar": None, "balanced_accuracy": None}


def _stability(reads: list[dict[str, float]]) -> dict:
    if len(reads) < 2:
        return {}
    first, second = reads[0], reads[1]
    shared = sorted(set(first) & set(second))
    if not shared:
        return {"shared": 0}
    gaps = [abs(first[item] - second[item]) for item in shared]
    return {
        "shared": len(shared),
        "identical": sum(1 for gap in gaps if gap == 0.0) / len(gaps),
        "within_0.05": sum(1 for gap in gaps if gap <= 0.05) / len(gaps),
        "mean_abs_gap": sum(gaps) / len(gaps),
        "max_abs_gap": max(gaps),
    }


def _summarise(
    rows: list[dict], labels: dict[str, dict[str, bool]], planted: list[dict]
) -> dict:
    """Per configuration, the held-out-free measures: AUC, best balanced accuracy, stability."""
    summary = {}
    groups: dict[tuple[str, str, str], list[dict]] = {}
    for row in rows:
        groups.setdefault((row["arm"], row["candidate"], row["level"]), []).append(row)
    for key, members in sorted(groups.items()):
        natural = [row for row in members if row["name"] in labels]
        scores: list[dict] = []
        for dimension in DIMENSIONS:
            pairs = [
                (row["probabilities"].get(dimension), labels[row["name"]][dimension])
                for row in natural
                if row["probabilities"].get(dimension) is not None
            ]
            if not pairs:
                continue
            values = [float(probability) for probability, _ in pairs]
            truth = [0 if consistent else 1 for _, consistent in pairs]
            scores.append(
                {
                    "dimension": dimension,
                    "n": len(pairs),
                    "inconsistent": sum(truth),
                    "auc": auc(values, truth),
                    "best": best_bar(values, truth),
                }
            )
        stability = [_stability(row["reads"]) for row in members]
        stability = [item for item in stability if item]
        plant_scores: dict[str, dict] = {}
        for kind in ("sound", "base", "unit", "template"):
            group = [
                row
                for row in members
                if row["name"].startswith(
                    f"{kind}:" if kind == "sound" else f"plant-{kind}:"
                )
            ]
            if not group:
                continue
            per_dimension: dict[str, list[float]] = {d: [] for d in DIMENSIONS}
            for row in group:
                for dimension in DIMENSIONS:
                    value = row["probabilities"].get(dimension)
                    if value is not None:
                        per_dimension[dimension].append(float(value))
            plant_scores[kind] = {
                dimension: (
                    sum(1 for value in values if value >= 0.5) / len(values)
                    if values
                    else None
                )
                for dimension, values in per_dimension.items()
            }
        summary["|".join(key)] = {
            "arm": key[0],
            "candidate": key[1],
            "level": key[2],
            "natural_reads": len(natural),
            "scores": scores,
            "stability": {
                "identical": (
                    sum(item["identical"] for item in stability) / len(stability)
                    if stability
                    else None
                ),
                "within_0.05": (
                    sum(item["within_0.05"] for item in stability) / len(stability)
                    if stability
                    else None
                ),
                "mean_abs_gap": (
                    sum(item["mean_abs_gap"] for item in stability) / len(stability)
                    if stability
                    else None
                ),
            },
            "planted_flag_rate_at_0.5": plant_scores,
            "calls": sum(row["calls"] for row in members),
            "cost_usd": sum(row["cost_usd"] for row in members),
        }
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--candidate", default="member", choices=["member", "pair", "family"]
    )
    parser.add_argument("--arms", default="jev-1.14")
    parser.add_argument("--levels", default="definition")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--ceiling-usd", type=float, default=6.0)
    parser.add_argument("--planted", action="store_true")
    parser.add_argument("--receipts", type=Path, default=RECEIPTS)
    args = parser.parse_args()

    corpus = _corpus()
    families = {record["family"]: record for record in corpus["families"]}
    labels = _labels()
    planted = _planted_kinds(families)
    targets = [
        {"name": name, "record": families[name]} for name in labels if name in families
    ]
    if args.planted:
        targets += [
            {"name": item["name"], "record": item["record"]} for item in planted
        ]
    arms = [arm.strip() for arm in args.arms.split(",") if arm.strip()]
    levels = [level.strip() for level in args.levels.split(",") if level.strip()]

    from iter_codex.standard_names import family_break_reading as fbr

    question_sha = fbr.question_sha256()
    receipts = _receipts(args.receipts)
    jobs = []
    for arm in arms:
        for level in levels:
            for target in targets:
                key = _key(arm, args.candidate, level, target["name"])
                if key in receipts:
                    continue
                jobs.append(
                    (arm, args.candidate, level, target["name"], target["record"])
                )
    print(f"jobs {len(jobs)} cached {len(receipts)} arms {arms} levels {levels}")

    spent = 0.0
    done = 0
    rows = [row for row in receipts.values() if row["candidate"] == args.candidate]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [
            pool.submit(_run_one, arm, candidate, level, name, record, question_sha)
            for arm, candidate, level, name, record in jobs
        ]
        for future in futures:
            row = future.result()
            rows.append(row)
            spent += row["cost_usd"]
            done += 1
            with args.receipts.open("a") as handle:
                handle.write(json.dumps(row) + "\n")
            if done % 20 == 0:
                print(f"done {done}/{len(jobs)} spent ${spent:.4f}", flush=True)
            if spent > args.ceiling_usd:
                print(f"STOPPED at ceiling {args.ceiling_usd}")
                break

    summary = _summarise(rows, labels, planted)
    payload = {
        "schema": "family-consistency-question-study",
        "question_sha256": question_sha,
        "corpus_sha256": corpus.get("sha256"),
        "candidate": args.candidate,
        "arms": arms,
        "levels": levels,
        "spend_usd": round(sum(row["cost_usd"] for row in rows), 6),
        "summary": summary,
        "rows": rows,
    }
    args.out.write_text(json.dumps(payload, indent=1) + "\n")
    for key, value in summary.items():
        print(
            key,
            json.dumps(value["stability"]),
            [f"{s['dimension']}:{s['auc']}" for s in value["scores"] if s["auc"]],
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
