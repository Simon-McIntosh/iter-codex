"""Read a stratified sample of the live catalog with the defect-detection passes.

The evidence driver for reading the whole dictionary's grammar needs once. It
draws a sample of live standard names across every physics group except
equilibrium, in proportion to each group's size under one recorded seed, and
runs the four detection passes over each name in reporting mode: a pass reports
what it sees and nothing is repaired, stored or written to the graph.

The sample matters because equilibrium is one group of 29 and the grammar gaps
that group's repair met are therefore a lower bound. A class of gap that
recurs across the other groups is one the grammar must carry for the whole
dictionary, not one it can carry for equilibrium alone.

The passes, their prompts and the context a pass may read are the ones the
repair round committed; this driver reuses them rather than restating them, so
a flag here means the same thing it meant there.

Every stage is resumable from the rows it has already written. The full case
files are regenerable and stay in the run directory; the repository keeps the
sample, the flags, the proposal and the checks.

Usage::

    uv run python docs/evidence/fragments/sn-case-file-generation/grammar-reading.py \\
        --stage sample
    uv run python ... --stage context
    uv run python ... --stage detect [--limit N]
    uv run python ... --stage analyse
    uv run python ... --check
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

NODE = "grammar-repair-rules"
SEED = 20261130
SAMPLE_SIZE = 200
EXCLUDED_DOMAIN = "equilibrium"
EXPECTED_GROUPS = 28

SAMPLE = ROOT / "grammar-reading-sample.json"
FLAGS = ROOT / "grammar-reading-flags.json"
PAGE = ROOT / "grammar-repair-rules.html"

RUN = Path(
    os.environ.get(
        "GRAMMAR_READING_RUN",
        "/home/ITER/mcintos/.config/reckon/crew/runs/"
        "r-20261122T184546390181-grammar-repair-rules",
    )
)
SAMPLE_ROWS = RUN / "grammar-reading-sample-rows.jsonl"
CASE_DIR = RUN / "grammar-reading-cases"
DETECT_ROWS = RUN / "grammar-reading-detect-rows.jsonl"

PASS_ORDER = ["qualifier", "subject", "multiplicity", "term"]
CONCURRENCY = 8

LIVE_STAGES = ["accepted", "reviewed", "drafted", "pending"]

_LIVE_QUERY = """
MATCH (sn:StandardName)
WHERE sn.name_stage IN $stages
RETURN sn.id AS name, sn.physics_domain AS domain
ORDER BY name
"""


def now() -> str:
    return datetime.now(UTC).isoformat()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")
        handle.flush()


def load_flagged_repair() -> Any:
    """The committed detection passes, loaded by path rather than restated."""
    path = ROOT / "flagged-repair.py"
    spec = importlib.util.spec_from_file_location("scfg_flagged_repair", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"{path} cannot be loaded")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_checks() -> int:
    """Run the collision check from this driver, which shares its inputs."""
    path = ROOT / "grammar-reading-checks.py"
    spec = importlib.util.spec_from_file_location("scfg_checks", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"{path} cannot be loaded")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return int(module.main([]))


def grammar_version() -> str:
    from importlib.metadata import version

    return version("imas-standard-names")


def vocabulary() -> dict[str, set[str]]:
    """Every closed-segment token the installed grammar admits, by segment."""
    from imas_standard_names import get_grammar_context

    context = get_grammar_context()
    out: dict[str, set[str]] = {}
    for section in context.get("vocabulary_sections") or []:
        segment = str(section.get("segment") or "")
        tokens = section.get("tokens") or []
        if segment and tokens:
            out[segment] = {str(token) for token in tokens}
    registry = (
        context.get("grammar", {}).get("vocabularies", {}).get("locus_registry", {})
    )
    if registry:
        out["locus_registry"] = {str(token) for token in registry}
    return out


def all_tokens(vocab: dict[str, set[str]]) -> set[str]:
    tokens: set[str] = set()
    for values in vocab.values():
        tokens |= values
    return tokens


def largest_remainder(sizes: dict[str, int], total: int) -> dict[str, int]:
    """Allocate *total* seats in proportion to size, every group at least one.

    A bare proportional split leaves the three smallest groups with no seat, so
    the sample would say nothing about them. One guaranteed seat each costs 28
    of 200 and buys the property the reading exists for: a gap recurring across
    the whole dictionary is seen in every group, not only the large ones.
    """
    floors = dict.fromkeys(sizes, 1)
    remaining = total - len(sizes)
    population = sum(sizes.values())
    exact = {
        group: remaining * size / population for group, size in sizes.items()
    }
    for group, value in exact.items():
        floors[group] += int(value)
    remainder = total - sum(floors.values())
    order = sorted(
        exact, key=lambda group: (exact[group] - floors[group], group), reverse=True
    )
    for group in order[:remainder]:
        floors[group] += 1
    return floors


# --------------------------------------------------------------------------- #
# Stages
# --------------------------------------------------------------------------- #


def stage_sample() -> int:
    from iter_codex.graph.client import GraphClient

    gc = GraphClient()
    rows = [
        dict(row)
        for row in gc.query(_LIVE_QUERY, stages=LIVE_STAGES)
        if row.get("name")
    ]
    by_group: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        domain = row.get("domain")
        if not domain or domain == EXCLUDED_DOMAIN:
            continue
        by_group[str(domain)].append(str(row["name"]))
    groups = sorted(by_group)
    if len(groups) != EXPECTED_GROUPS:
        raise RuntimeError(
            f"expected {EXPECTED_GROUPS} groups besides {EXCLUDED_DOMAIN}, "
            f"found {len(groups)}: {groups}"
        )
    sizes = {group: len(by_group[group]) for group in groups}
    allocation = largest_remainder(sizes, SAMPLE_SIZE)
    drawn: dict[str, list[str]] = {}
    for group in groups:
        pool = sorted(by_group[group])
        take = min(allocation[group], len(pool))
        rng = random.Random(f"{SEED}:{group}")
        drawn[group] = sorted(rng.sample(pool, take))
    total_drawn = sum(len(names) for names in drawn.values())
    document = {
        "node": NODE,
        "seed": SEED,
        "requested": SAMPLE_SIZE,
        "drawn": total_drawn,
        "population": {
            "live_names": len(rows),
            "excluding": EXCLUDED_DOMAIN,
            "sampled_population": sum(sizes.values()),
            "groups": len(groups),
        },
        "groups": {
            group: {
                "size": sizes[group],
                "allocated": allocation[group],
                "drawn": len(drawn[group]),
                "names": drawn[group],
            }
            for group in groups
        },
        "grammar_version": grammar_version(),
        "recorded_at": now(),
    }
    SAMPLE.write_text(json.dumps(document, indent=1, sort_keys=True) + "\n")
    SAMPLE_ROWS.unlink(missing_ok=True)
    for group in sorted(drawn):
        for name in drawn[group]:
            append_jsonl(SAMPLE_ROWS, {"name": name, "group": group})
    print(
        f"drew {total_drawn} of {sum(sizes.values())} names across {len(groups)} "
        f"groups (seed {SEED})",
        file=sys.stderr,
    )
    return 0


def stage_context(limit: int | None = None) -> int:
    from iter_codex.graph.client import GraphClient
    from iter_codex.standard_names.case_file import build_name_case_file

    rows = read_jsonl(SAMPLE_ROWS)
    if limit:
        rows = rows[:limit]
    CASE_DIR.mkdir(parents=True, exist_ok=True)
    gc = GraphClient()
    started = time.time()
    for index, row in enumerate(rows, 1):
        name = row["name"]
        target = CASE_DIR / f"{name}.json"
        if target.exists():
            continue
        try:
            record = build_name_case_file(name, gc=gc)
            document = record.model_dump(mode="json")
        except Exception as error:  # noqa: BLE001 - recorded, resumable
            append_jsonl(
                RUN / "grammar-reading-context-errors.jsonl",
                {"name": name, "error": f"{type(error).__name__}: {error}"},
            )
            continue
        target.write_text(json.dumps(document, sort_keys=True))
        if index % 20 == 0:
            print(
                f"context {index}/{len(rows)} in {time.time() - started:.0f}s",
                file=sys.stderr,
            )
    built = len(list(CASE_DIR.glob("*.json")))
    print(f"case files on disk: {built}", file=sys.stderr)
    return 0


class Runner:
    def __init__(self, module: Any) -> None:
        self.module = module
        self.rows = read_jsonl(DETECT_ROWS)
        self.seen = {
            (row["member"], row["pass"]): row
            for row in self.rows
            if not row.get("error")
        }
        self.semaphore = asyncio.Semaphore(CONCURRENCY)
        self.spent = 0.0
        self.calls = 0
        self.lock = asyncio.Lock()

    async def detect(
        self,
        member: str,
        pass_name: str,
        record: dict[str, Any],
        context: dict[str, Any],
    ) -> None:
        if (member, pass_name) in self.seen:
            return
        system = self.module.pass_system(pass_name)
        user = self.module.pass_user(pass_name, record, context)
        row: dict[str, Any]
        try:
            async with self.semaphore:
                parsed, meta = await self.module.BENCH.call_model(
                    self.module.LOCAL_MODEL, system, user, self.module.FlagOut
                )
            body = parsed.model_dump()
            row = {
                "member": member,
                "pass": pass_name,
                "model": self.module.LOCAL_MODEL,
                "flag": bool(body.get("flag")),
                "quote": body.get("quote") or "",
                "rule": body.get("rule") or "",
                "reason": body.get("reason") or "",
                "cost_usd": meta.get("cost", 0.0),
                "input_tokens": meta.get("input_tokens", 0),
                "output_tokens": meta.get("output_tokens", 0),
                "recorded_at": now(),
            }
        except Exception as error:  # noqa: BLE001 - recorded and retried on resume
            row = {
                "member": member,
                "pass": pass_name,
                "model": self.module.LOCAL_MODEL,
                "flag": False,
                "error": f"{type(error).__name__}: {error}",
                "recorded_at": now(),
            }
        async with self.lock:
            self.spent += float(row.get("cost_usd", 0.0))
            self.calls += 1
            append_jsonl(DETECT_ROWS, row)


async def _detect(limit: int | None, names: list[str] | None) -> None:
    module = load_flagged_repair()
    rows = read_jsonl(SAMPLE_ROWS)
    if names:
        wanted = set(names)
        rows = [row for row in rows if row["name"] in wanted]
    if limit:
        rows = rows[:limit]
    runner = Runner(module)
    tasks = []
    for row in rows:
        path = CASE_DIR / f"{row['name']}.json"
        if not path.exists():
            continue
        case = json.loads(path.read_text())
        record = (case.get("content") or {}).get("incumbent") or {}
        record = {"name": row["name"], **record}
        context = module.build_context(case)
        for pass_name in PASS_ORDER:
            tasks.append(runner.detect(row["name"], pass_name, record, context))
    await asyncio.gather(*tasks)
    print(
        f"detect: {runner.calls} calls this run, {len(runner.seen) + runner.calls} "
        f"rows, spend USD {runner.spent:.4f}",
        file=sys.stderr,
    )


def stage_detect(limit: int | None = None, names: list[str] | None = None) -> int:
    asyncio.run(_detect(limit, names))
    return 0


# --------------------------------------------------------------------------- #
# Analysis
# --------------------------------------------------------------------------- #


def latest_flags() -> dict[tuple[str, str], dict[str, Any]]:
    latest: dict[tuple[str, str], dict[str, Any]] = {}
    for row in read_jsonl(DETECT_ROWS):
        if row.get("error"):
            continue
        latest[(row["member"], row["pass"])] = row
    return latest


def normalise_term(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.strip().lower()).strip("_")


def token_index(vocab: dict[str, set[str]]) -> dict[str, set[str]]:
    """Reverse index: token -> segments admitting it."""
    index: dict[str, set[str]] = defaultdict(set)
    for segment, tokens in vocab.items():
        for token in tokens:
            index[token].add(segment)
    return dict(index)


def expressible_words(text: str, tokens: set[str]) -> tuple[list[str], list[str]]:
    """Split *text* into content words that a token covers and ones that miss.

    A word "is covered" when it, or the two-word phrase it starts, normalises to
    a token the closed vocabulary admits. This is a reporting aid: it shows
    which of a flag's quoted words the grammar can already spell, so a gap that
    the vocabulary cannot spell stands out from one a repair could supply.
    """
    words = [word for word in re.findall(r"[a-zA-Z][a-zA-Z0-9\-]*", text or "")]
    covered: list[str] = []
    missing: list[str] = []
    for index, word in enumerate(words):
        key = normalise_term(word)
        phrase = (
            normalise_term(f"{word} {words[index + 1]}")
            if index + 1 < len(words)
            else ""
        )
        if key in tokens or (phrase and phrase in tokens):
            covered.append(word)
        elif len(word) > 2:
            missing.append(word)
    return covered, missing


def stage_analyse() -> int:
    sample = json.loads(SAMPLE.read_text())
    vocab = vocabulary()
    tokens = all_tokens(vocab)
    latest = latest_flags()
    errors = [
        row for row in read_jsonl(DETECT_ROWS) if row.get("error")
    ]
    flags: list[dict[str, Any]] = []
    per_pass: Counter[str] = Counter()
    flagged_names: set[str] = set()
    for (member, pass_name), row in sorted(latest.items()):
        if not row.get("flag"):
            continue
        covered, missing = expressible_words(row.get("quote") or "", tokens)
        flags.append(
            {
                "member": member,
                "group": sample["groups"]
                and next(
                    (
                        group
                        for group, body in sample["groups"].items()
                        if member in body["names"]
                    ),
                    "",
                ),
                "pass": pass_name,
                "quote": row.get("quote") or "",
                "rule": row.get("rule") or "",
                "reason": row.get("reason") or "",
                "vocabulary_covers": covered,
                "vocabulary_misses": missing,
                "grammar_cannot_spell": bool(missing),
            }
        )
        per_pass[pass_name] += 1
        flagged_names.add(member)
    coverage = {
        "sampled": sample["drawn"],
        "names_with_a_case_file": len({m for m, _ in latest}),
        "names_flagged": len(flagged_names),
        "flags": len(flags),
        "flags_by_pass": dict(per_pass),
        "detection_errors": len(errors),
        "model": load_flagged_repair().LOCAL_MODEL,
        "grammar_version": grammar_version(),
    }
    FLAGS.write_text(
        json.dumps(
            {
                "node": NODE,
                "seed": sample["seed"],
                "coverage": coverage,
                "flags": flags,
                "recorded_at": now(),
            },
            indent=1,
            sort_keys=True,
        )
        + "\n"
    )
    print(json.dumps(coverage, indent=1), file=sys.stderr)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=["sample", "context", "detect", "analyse"],
        required=False,
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--names", nargs="*", default=None)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    if args.check:
        return run_checks()
    if args.stage == "sample":
        return stage_sample()
    if args.stage == "context":
        return stage_context(args.limit)
    if args.stage == "detect":
        return stage_detect(args.limit, args.names)
    if args.stage == "analyse":
        return stage_analyse()
    parser.error("one of --stage or --check is required")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
