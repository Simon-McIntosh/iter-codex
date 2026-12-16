"""Fit the name-domain seat's bar on labelled standard names.

For every labelled name the seat answers its own question — the domains that
name's DD sources supply — and the script records the probability it gave the
domain it chose. A decision counts as correct when the chosen domain is the
name's label. The bar is then the highest probability at which at most one name
in twenty of the names the seat got right is refused, which is the rule the
carried bar came from; the accuracy and coverage above and below it are
reported with Wilson intervals on the validation split.

Reads the labelled sheet and the DD path domains it names. Writes one results
file. It makes model calls, so it records their cost beside the decisions.

    UV_PROJECT_ENVIRONMENT=<repo>/.venv PYTHONPATH=<repo> \
        python docs/evidence/fragments/sn-full-dd-continuation/name-domain-fit-run.py
"""

from __future__ import annotations

import asyncio
import json
import math
from datetime import UTC, datetime
from pathlib import Path

from iter_codex.graph.client import GraphClient
from iter_codex.standard_names import domain_decision as dd

HERE = Path(__file__).resolve().parent
STEM = Path(__file__).stem.removesuffix("-run")
RESULTS = HERE / f"{STEM}-results.json"
SHEET = HERE.parent / "sn-catalog-grouping" / "scg-domain-label-sheet.json"
MODEL = dd.NAME_DOMAIN_SEAT.model
REFUSAL_SHARE = 0.05

#: Bounded: the sheet's own source paths, read once. An indexed read over a
#: named set, not a scan.
_PATH_DOMAINS = """
MATCH (dd:IMASNode)
WHERE dd.id IN $paths
RETURN dd.id AS path, dd.physics_domain AS domain
"""


def wilson(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total == 0:
        return (0.0, 1.0)
    p = successes / total
    denom = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def load_sheet() -> list[dict]:
    data = json.loads(SHEET.read_text(encoding="utf-8"))
    names = data["sample"] + data.get("reference", [])
    return [name for name in names if name.get("label") and name.get("sources")]


def path_domains(paths: list[str]) -> dict[str, str | None]:
    # A DD node's id carries no prefix; the sheet's paths do.
    bare = [path.removeprefix("dd:") for path in paths]
    with GraphClient() as client:
        rows = client.query(_PATH_DOMAINS, paths=bare)
    by_bare = {str(row["path"]): row.get("domain") for row in rows}
    return {path: by_bare.get(path.removeprefix("dd:")) for path in paths}


async def measure(label_rows: list[dict], domains: dict[str, str | None]) -> dict:
    ids_map = dd.ids_domain_map()
    decided: list[dict] = []
    cost_total = 0.0
    for index, row in enumerate(label_rows, start=1):
        sources = {
            str(source["path"]): domains.get(str(source["path"]))
            for source in row["sources"]
            if source.get("path")
        }
        options = dd.candidate_domains(sources, ids_map)
        if len(options) <= 1:
            # One candidate is taken without a call, at probability 1.0: it is
            # the same decision the pipeline would make, so it is recorded.
            recorded = {
                "name": row["name"],
                "split": row.get("split"),
                "label": row["label"],
                "candidates": list(options),
                "choice": options[0] if options else None,
                "probability": 1.0 if options else None,
                "measured": False,
            }
        else:
            results, cost = await dd.decide_batch(
                [
                    dd.build_state(
                        row["name"],
                        row.get("description") or "",
                        sources,
                        ids_map,
                        options,
                    )
                ],
                dd.build_question(options),
                model=MODEL,
                service=dd.SERVICE_TAG,
                concurrency=1,
            )
            cost_total += cost or 0.0
            answer = None
            if results and results[0]:
                answers = results[0][0]
                if isinstance(answers, dict):
                    answer = answers.get(dd.QUESTION)
            choice = answer.get("choice") if isinstance(answer, dict) else None
            probabilities = (
                {
                    str(k): float(v)
                    for k, v in (answer.get("probabilities") or {}).items()
                }
                if isinstance(answer, dict)
                else {}
            )
            recorded = {
                "name": row["name"],
                "split": row.get("split"),
                "label": row["label"],
                "candidates": list(options),
                "choice": choice,
                "probability": probabilities.get(str(choice)),
                "measured": True,
            }
        recorded["label_reachable"] = row["label"] in options
        recorded["correct"] = (
            recorded["choice"] is not None and recorded["choice"] == recorded["label"]
        )
        decided.append(recorded)
        if index % 25 == 0:
            print(f"{index}/{len(label_rows)} names, ${cost_total:.4f}", flush=True)
    return {"cost_usd": cost_total, "decisions": decided}


def fit_bar(decisions: list[dict]) -> dict:
    """The highest bar that refuses at most one correct name in twenty."""
    scored = [
        d
        for d in decisions
        if d["probability"] is not None and d["correct"] and d["label_reachable"]
    ]
    if not scored:
        return {"bar": None, "reason": "no correct measured decision"}
    probabilities = sorted(d["probability"] for d in scored)
    allowed = int(len(scored) * REFUSAL_SHARE)
    # Highest observed probability whose refusals stay within the allowance.
    grid = sorted({round(p, 4) for p in probabilities})
    chosen = None
    for candidate in grid:
        refused = sum(1 for p in probabilities if p < candidate)
        if refused <= allowed:
            chosen = candidate
    result = {"bar": chosen, "refused_correct": None}
    if chosen is not None:
        result["refused_correct"] = sum(1 for p in probabilities if p < chosen)
        result["refusal_share"] = result["refused_correct"] / len(scored)
    return result


def summarise(decisions: list[dict], bar: float | None) -> dict:
    out: dict = {}
    for split in ("calibration", "validation", None):
        rows = [d for d in decisions if d.get("split") == split]
        if not rows:
            continue
        measured = [
            d for d in rows if d["probability"] is not None and d["label_reachable"]
        ]
        correct = [d for d in measured if d["correct"]]
        decided = [
            d
            for d in rows
            if d["label_reachable"]
            and bar is not None
            and (d["probability"] or 0) >= bar
        ]
        decided_correct = [d for d in decided if d["correct"]]
        low, high = wilson(len(decided_correct), len(decided))
        key = split or "unsplit"
        out[key] = {
            "names": len(rows),
            "measured": len(measured),
            "correct": len(correct),
            "accuracy_all": (len(correct) / len(measured)) if measured else None,
            "decided": len(decided),
            "decided_correct": len(decided_correct),
            "accuracy_decided": (len(decided_correct) / len(decided))
            if decided
            else None,
            "accuracy_decided_interval": [round(low, 4), round(high, 4)],
            "coverage": (len(decided) / len(rows)) if rows else None,
        }
    return out


def main() -> None:
    label_rows = load_sheet()
    paths = sorted(
        {
            str(source["path"])
            for row in label_rows
            for source in row["sources"]
            if source.get("path")
        }
    )
    domains = path_domains(paths)
    measured = asyncio.run(measure(label_rows, domains))
    decisions = measured["decisions"]
    fitted = fit_bar(decisions)
    bar = fitted["bar"]
    payload = {
        "seat": dd.NAME_DOMAIN_SEAT.model,
        "question_sha256": dd.question_sha256(),
        "guidance_sha256": dd.guidance_sha256(),
        "rules_version": dd.NAME_DOMAIN_SEAT.rules_version,
        "ran_at": datetime.now(UTC).isoformat(),
        "sheet": str(SHEET.relative_to(HERE.parents[3])),
        "labels": "the sheet's reference domains: the source-domain reference over ids and paths, plus the lead-approved subset",
        "path_domains_resolved": sum(1 for value in domains.values() if value),
        "labels_outside_candidates": sum(
            1 for d in decisions if not d["label_reachable"]
        ),
        "label_reach_note": (
            "A label outside the candidate set cannot be chosen: the seat is "
            "offered only the domains the name's DD sources supply. Such names "
            "are counted and take no part in the bar fit, which is measured on "
            "the names the seat could answer at all."
        ),
        "paths_asked": len(paths),
        "bar_carried": dd.NAME_DOMAIN_SEAT.threshold,
        "fitted": fitted,
        "summaries": summarise(decisions, bar),
        "summaries_at_carried_bar": summarise(decisions, dd.NAME_DOMAIN_SEAT.threshold),
        "cost_usd": measured["cost_usd"],
        "decisions": decisions,
    }
    RESULTS.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in payload.items() if k != "decisions"}, indent=2))


if __name__ == "__main__":
    main()
