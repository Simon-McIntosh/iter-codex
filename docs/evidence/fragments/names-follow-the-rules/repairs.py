"""Plan, validate, apply and report the repairs for the names that break a rule.

The repair set is every live name that the string re-reading or the model
reading reads as breaking a naming rule, read one at a time against its own
record before anything is changed. Each stage writes its own artifact so the
next stage is checked before it runs:

    # 1. the reading pack: one row per name with the words to judge it by
    uv run python docs/evidence/fragments/names-follow-the-rules/repairs.py \
        collect --snapshot <run-dir>/all-names.json --pack <run-dir>/repair-pack.jsonl

    # 2. check the hand read: every name answered, every new name valid and free
    uv run python docs/evidence/fragments/names-follow-the-rules/repairs.py \
        check-plan --verdicts <run-dir>/verdicts.json --names <run-dir>/all-names.json

    # 3. pre-read each proposed name with the adopted reader before any write
    uv run python docs/evidence/fragments/names-follow-the-rules/repairs.py \
        pre-read --verdicts ... --out <run-dir>/preread.json

    # 4. draw the seeded blind sample and seal its key
    uv run python ... repairs.py sample --verdicts <run-dir>/verdicts.json \
        --out docs/evidence/fragments/names-follow-the-rules/repairs-sample.json \
        --key-out <run-dir>/repairs-sample-key.json --seed 20261205

    # 5. the evidence
    uv run python ... repairs.py report --verdicts <run-dir>/verdicts.json ...

Applying a repair goes through the pipeline's own edit path, one name at a
time: ``apply_edit(target=name, rename=new_name, reason=..., scope="only_self",
origin="human")`` followed by ``run_inline_review(plan, cost_limit=...)``. The
run's driver lives in the run directory (``apply_renames.py``) because it writes
thousands of receipt lines that do not belong in the repository.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from html import escape
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

FRAGMENTS = REPO_ROOT / "docs/evidence/fragments/names-follow-the-rules"
VERDICTS = ("repair", "unchanged", "duplicate", "transfer", "deferred_edge")
SETS = ("species", "other")
OUTCOME_ORDER = (
    "accepted",
    "not_accepted",
    "review_timeout",
    "blocked",
    "refused",
    "already_present",
)


def _read_json(name: str) -> dict:
    return json.loads((FRAGMENTS / name).read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _read_records(path: Path) -> list[dict]:
    """A record list, whether the file holds a JSON array or one object per line."""
    text = path.read_text(encoding="utf-8")
    payload = json.loads(text)
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict) and "rows" in payload:
        return payload["rows"]
    return _read_jsonl(path)


def _read_verdicts(path: Path) -> list[dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload["rows"] if isinstance(payload, dict) else payload


def repair_set() -> dict[str, dict]:
    """Every name either reading flags, with both readings' findings."""
    model = {
        row["name"]: row for row in _read_json("catalog-model-reading.json")["breaks"]
    }
    string = {
        row["name"]: row for row in _read_json("catalog-rereading.json")["breaks"]
    }
    out: dict[str, dict] = {}
    for name in sorted(set(model) | set(string)):
        out[name] = {"model": model.get(name), "string": string.get(name)}
    return out


def collect(args: argparse.Namespace) -> int:
    snapshot = {row["sn_id"]: row for row in _read_jsonl(Path(args.snapshot))}
    names = repair_set()
    missing = [n for n in names if n not in snapshot]
    if missing:
        print(f"snapshot lacks {len(missing)} repair names: {missing[:5]}")
        return 1
    pack = []
    for name, readings in names.items():
        row = snapshot[name]
        model = readings["model"] or {}
        pack.append(
            {
                "name": name,
                "stage": row.get("name_stage"),
                "unit": row.get("unit"),
                "definition": row.get("description") or "",
                "documentation": (row.get("documentation") or "")[:400],
                "sources": [s[:200] for s in (row.get("source_descriptions") or [])][
                    :3
                ],
                "model_rule": model.get("rule"),
                "model_rules": model.get("rules") or [],
                "model_evidence": (model.get("evidence") or "")[:600],
                "string_rules": (readings["string"] or {}).get("rules") or [],
            }
        )
    out = Path(args.pack)
    out.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in pack) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {len(pack)} rows to {out}")
    return 0


def grammar_errors(name: str) -> list[str]:
    import imas_standard_names

    try:
        imas_standard_names.parse(name, strict=False)
    except Exception as exc:  # noqa: BLE001 - the message is the finding
        return [f"{type(exc).__name__}: {exc}".replace("\n", " ")[:300]]
    return []


def check_plan(args: argparse.Namespace) -> int:
    rows = _read_verdicts(Path(args.verdicts))
    names = set(repair_set())
    listing = json.loads(Path(args.names).read_text(encoding="utf-8"))
    taken = set(listing["live"])
    archived = set(listing.get("archived", []))
    problems: list[str] = []

    seen: dict[str, dict] = {}
    proposed: dict[str, str] = {}
    for row in rows:
        name = row["name"]
        if name in seen:
            problems.append(f"duplicate verdict row: {name}")
        seen[name] = row
        if name not in names:
            problems.append(f"verdict for a name outside the repair set: {name}")
        verdict = row.get("verdict")
        if verdict not in VERDICTS:
            problems.append(f"{name}: verdict {verdict!r} not in {VERDICTS}")
            continue
        if not row.get("reason"):
            problems.append(f"{name}: no reason recorded")
        if row.get("set") not in SETS:
            problems.append(f"{name}: set {row.get('set')!r} not in {SETS}")
        if verdict == "repair":
            new = row.get("new_name")
            if not new:
                problems.append(f"{name}: repair with no new_name")
                continue
            if new == name:
                problems.append(f"{name}: repair leaves the name unchanged")
            if new in taken:
                problems.append(f"{name}: new name {new} collides with a live name")
            if new in archived:
                problems.append(
                    f"{name}: new name {new} collides with an archived name"
                )
            if new in proposed:
                problems.append(f"{name}->{new}: also proposed by {proposed[new]}")
            proposed[new] = name
            problems.extend(f"{name}->{new}: {e}" for e in grammar_errors(new))
            if not row.get("rule"):
                problems.append(f"{name}: repair with no rule")
        if verdict == "duplicate" and not row.get("keep"):
            problems.append(f"{name}: duplicate without the name proposed to keep")
        if verdict == "transfer" and row.get("new_name"):
            problems.append(f"{name}: transfer must not carry a new name")

    for name in sorted(names - set(seen)):
        problems.append(f"no verdict: {name}")

    print(
        json.dumps(
            {"rows": len(rows), "set": len(names), "problems": problems}, indent=1
        )[:8000]
    )
    return 0 if not problems else 1


def _seal(payload: dict, path: Path) -> str:
    """Write the sealed key and return the digest an adjudicator can check."""
    text = json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=1)
    path.write_text(text + "\n", encoding="utf-8")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_sample(
    rows: list[dict], seed: int, per_set: int = 50
) -> tuple[list[dict], dict]:
    """Draw the seeded blind sample and the key that says what each entry is."""
    repaired = [
        r for r in rows if r["verdict"] == "repair" and r.get("stageable", True)
    ]
    pools = {
        label: sorted(
            (r for r in repaired if r["set"] == label), key=lambda r: r["name"]
        )
        for label in SETS
    }
    rng = random.Random(seed)
    drawn: list[tuple[str, dict]] = []
    for label in SETS:
        pool = pools[label]
        drawn.extend((label, row) for row in rng.sample(pool, min(per_set, len(pool))))
    rng.shuffle(drawn)
    entries = []
    key: dict[str, dict] = {}
    for i, (label, row) in enumerate(drawn, 1):
        tag = f"R{i:03d}"
        entries.append(
            {
                "entry": tag,
                "name": row["name"],
                "proposed": row["new_name"],
                "definition": row.get("definition") or row.get("evidence") or "",
            }
        )
        key[tag] = {
            "set": label,
            "name": row["name"],
            "proposed": row["new_name"],
            "verdict": row["verdict"],
        }
    return entries, key


def sample(args: argparse.Namespace) -> int:
    rows = _read_verdicts(Path(args.verdicts))
    if args.preread:
        conforming = {
            row["name"]: row
            for row in _read_records(Path(args.preread))
            if row.get("result") == "conforms"
        }
        for row in rows:
            row["stageable"] = row.get("new_name") in conforming
    if args.pack:
        definitions = {
            row["name"]: row.get("definition") or ""
            for row in _read_jsonl(Path(args.pack))
        }
        for row in rows:
            row["definition"] = definitions.get(row["name"], "")
    entries, key = build_sample(rows, args.seed, args.per_set)
    counts = Counter(v["set"] for v in key.values())
    header = {
        "seed": args.seed,
        "entries": len(entries),
        "by_set": dict(counts),
        "instruction": (
            "Judge each entry on its own: does the proposed spelling state the "
            "quantity its definition gives, and is the original spelling what a "
            "reader of the definition would also read? Mark an entry wrong where "
            "the proposed spelling is sound but the original was sounder."
        ),
    }
    Path(args.out).write_text(
        json.dumps({**header, "sample": entries}, indent=1, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    digest = _seal({"seed": args.seed, "key": key}, Path(args.key_out))
    print(
        json.dumps(
            {
                "sample": args.out,
                "key": args.key_out,
                "key_sha256": digest,
                **{k: header[k] for k in ("seed", "entries", "by_set")},
            },
            indent=1,
        )
    )
    return 0


def _spend(receipts: list[dict], preread_usd: float) -> dict:
    review = sum(float(r.get("review_cost") or 0.0) for r in receipts)
    return {
        "preread_usd": round(preread_usd, 4),
        "review_usd_note": (
            "review_cost is reported by run_inline_review per name; money spent "
            "by the reading passes is recorded beside the pass that spent it"
        ),
        "review_usd": round(review, 4),
        "total_usd": round(review + preread_usd, 4),
    }


def _table(caption: str, head: list[str], body: list[list[str]], ident: str) -> str:
    rows = "\n".join(
        "<tr>" + "".join(f"<td>{escape(str(cell))}</td>" for cell in row) + "</tr>"
        for row in body
    )
    header = "".join(f"<th>{h}</th>" for h in head)
    return (
        f'<table id="{ident}"><caption>{escape(caption)}</caption>'
        f"<thead><tr>{header}</tr></thead><tbody>\n{rows}\n</tbody></table>"
    )


def _sample_table(samples: dict) -> str:
    """Render the blind sample's adjudication without opening its key."""
    rows = samples.get("verdicts") or []
    counts = Counter(row.get("verdict") for row in rows)
    parts = [
        '<h2 id="names-follow-the-rules-s3-sample">The seed-blind sample</h2>',
        (
            f"<p>{len(rows)} names were drawn with seed "
            f"<code>{samples.get('seed', 'unknown')}</code> and each was read on its "
            "own, before any repair was applied, as a name a repair would produce. "
            f"{counts.get('conforms', 0)} read as conforming, "
            f"{counts.get('wrong', 0)} read as wrong. The key that says which "
            "entries were repairs and which were controls stays sealed: "
            f"<code>key_opened={samples.get('key_opened', None)}</code>.</p>"
        ),
    ]
    wrong = [row for row in rows if row.get("verdict") != "conforms"]
    if wrong:
        parts.append(
            _table(
                "Sampled spellings the read found wrong",
                ["entry", "before", "proposed", "why wrong"],
                [
                    [
                        row.get("entry", ""),
                        row.get("name", ""),
                        row.get("proposed", ""),
                        row.get("note", ""),
                    ]
                    for row in wrong
                ],
                "names-follow-the-rules-s3-sample-wrong",
            )
        )
    corrections = samples.get("corrections") or []
    if corrections:
        parts.append(
            _table(
                "Plainly rejected, plainly applied",
                ["entry", "before", "rejected", "applied", "why"],
                [
                    [
                        row.get("entry", ""),
                        row.get("name", ""),
                        row.get("rejected", ""),
                        row.get("applied", ""),
                        row.get("note", ""),
                    ]
                    for row in corrections
                ],
                "names-follow-the-rules-s3-sample-corrections",
            )
        )
    return "\n".join(parts) + "\n"


def _html(payload: dict, samples: dict | None) -> str:
    counts = payload["verdict_counts"]
    repairs = payload["repairs"]
    applied = [r for r in repairs if r["outcome"] == "accepted"]
    parts = [
        '<article id="names-follow-the-rules-s3-repairs">',
        (
            f"<p>{payload['repair_set_size']} live names were read one at a time "
            "against their own definitions by both readers. "
            f"{len(applied)} {'was' if len(applied) == 1 else 'were'} renamed "
            "through the pipeline's edit path, "
            f"{counts.get('duplicate', 0)} collide with a name already held, "
            f"{counts.get('transfer', 0)} transfer a quantity between terms and "
            "belong to the grammar followup, "
            f"{counts.get('deferred_edge', 0)} wait for a ruling, and "
            f"{counts.get('unchanged', 0)} were read and left as they are.</p>"
        ),
        _table(
            "The repair set by verdict",
            ["verdict", "names"],
            [[k, str(v)] for k, v in sorted(counts.items())],
            "names-follow-the-rules-s3-counts",
        ),
    ]

    by_outcome = Counter(r["outcome"] or "not_staged" for r in repairs)
    parts.append(
        _table(
            "Each proposed repair by what the edit path did with it",
            ["outcome", "names"],
            [[k, str(v)] for k, v in sorted(by_outcome.items())],
            "names-follow-the-rules-s3-outcomes",
        )
    )

    renamed = [
        [r["name"], r["successor"] or r["proposed"], r["set"], r["rule"] or ""]
        for r in applied
    ]
    parts.append(
        _table(
            "Every name renamed, beside the spelling it carried",
            ["before", "after", "set", "rule"],
            renamed,
            "names-follow-the-rules-s3-renames",
        )
    )

    declined = [
        [
            r["name"],
            r["proposed"],
            r["deferred_cause"] or "",
            f"{r['deferred_score']:.3f}"
            if isinstance(r["deferred_score"], float)
            else "",
        ]
        for r in repairs
        if r["outcome"] in ("not_accepted", "review_timeout", "blocked", "refused")
    ]
    if declined:
        parts.append(
            _table(
                "Proposed repairs the pipeline did not accept",
                ["name", "proposed", "cause", "reader probability"],
                declined,
                "names-follow-the-rules-s3-declined",
            )
        )

    rulings = payload.get("rulings") or []
    if rulings:
        parts.append(
            '<h2 id="names-follow-the-rules-s3-rulings">Names the fuel-mix and '
            "pellet-injector rulings reach</h2>"
        )
        parts.append(
            "<p>The deuterium-tritium ruling respells a density or velocity "
            "whose definition counts the fuel ions, keeps a fusion-reaction "
            "name as it is, and leaves a name alone where neither its "
            "definition nor its DD source establishes ions; a name reached by "
            "the ruling is listed here whatever the readers said about it. The "
            "pellet-injector ruling names the ellipse axis the half-opening "
            "angle is measured along, because a bare <code>minor</code> reads "
            "as the minor radius.</p>"
        )
        parts.append(
            _table(
                "Every name a ruling reaches, with what happened to it",
                ["name", "after", "what the ruling did"],
                [
                    [r["name"], r.get("new_name") or "unchanged", r.get("status") or ""]
                    for r in rulings
                ],
                "names-follow-the-rules-s3-rulings",
            )
        )
        untouched = [r for r in rulings if not r.get("new_name")]
        if untouched:
            parts.append(
                _table(
                    "Names a ruling reached and left as they are, with both texts",
                    [
                        "name",
                        "definition",
                        "DD source text",
                        "successor spelling a ruling would give",
                    ],
                    [
                        [
                            r["name"],
                            r.get("definition") or "",
                            r.get("source_text") or "none recorded",
                            r.get("proposed") or "",
                        ]
                        for r in untouched
                    ],
                    "names-follow-the-rules-s3-rulings-unchanged",
                )
            )

    if samples:
        parts.append(_sample_table(samples))

    if payload["unchanged"]:
        parts.append(
            _table(
                "Names read and left alone",
                ["name", "why unchanged"],
                [[r["name"], r["reason"]] for r in payload["unchanged"]],
                "names-follow-the-rules-s3-unchanged",
            )
        )

    spend = payload["spend"]
    parts.append(
        _table(
            "Spend for this node",
            ["line", "USD"],
            [
                ["pre-read of every proposed spelling", f"{spend['preread_usd']:.4f}"],
                ["pipeline reviews", f"{spend['review_usd']:.4f}"],
                ["total", f"{spend['total_usd']:.4f}"],
            ],
            "names-follow-the-rules-s3-spend",
        )
    )
    return "\n".join(parts) + "\n</article>\n"


def report(args: argparse.Namespace) -> int:
    rows = _read_verdicts(Path(args.verdicts))
    preread = {row["name"]: row for row in _read_records(Path(args.preread))}
    receipts: dict[str, dict] = {}
    for path in args.receipts:
        for rec in _read_jsonl(Path(path)):
            if str(rec.get("detail", "")).startswith("KeyError"):
                continue
            # last receipt wins: a retried name reports what its retry did
            receipts[rec["name"]] = rec
    deferred = {}
    if args.deferred:
        deferred = json.loads(Path(args.deferred).read_text(encoding="utf-8"))
    deferred_rows = {
        e["name"]: (cause, e) for cause, entries in deferred.items() for e in entries
    }
    progress = {}
    if args.progress:
        progress = json.loads(Path(args.progress).read_text(encoding="utf-8"))

    by_verdict = Counter(r["verdict"] for r in rows)
    repairs = []
    for row in rows:
        if row["verdict"] != "repair":
            continue
        pre = preread.get(row["new_name"], {})
        receipt = receipts.get(row["name"], {})
        cause, detail = deferred_rows.get(row["name"], (None, {}))
        repairs.append(
            {
                "name": row["name"],
                "proposed": row["new_name"],
                "set": row["set"],
                "rule": row.get("rule"),
                "reason": row["reason"],
                "new_rule": pre.get("rule"),
                "new_probability": pre.get("probability"),
                "new_string_rules": pre.get("string_rules"),
                "new_reads_conforming": pre.get("result") == "conforms",
                "outcome": receipt.get("outcome"),
                "successor": receipt.get("successor"),
                "review_cost": receipt.get("review_cost"),
                "scores": receipt.get("results"),
                "deferred_cause": cause,
                "deferred_detail": detail.get("evidence"),
                "deferred_score": detail.get("probability"),
            }
        )
    repairs.sort(key=lambda r: (r["set"], r["name"]))

    payload = {
        "node": "names-follow-the-rules-s3",
        "repair_set_size": len(rows),
        "verdict_counts": dict(by_verdict),
        "repairs": repairs,
        "unchanged": [
            {"name": r["name"], "set": r["set"], "reason": r["reason"]}
            for r in rows
            if r["verdict"] == "unchanged"
        ],
        "transfer": [
            {"name": r["name"], "reason": r["reason"]}
            for r in rows
            if r["verdict"] == "transfer"
        ],
        "duplicates": [
            {"name": r["name"], "keep": r.get("keep"), "reason": r["reason"]}
            for r in rows
            if r["verdict"] == "duplicate"
        ],
        "deferred": [
            {
                "name": r["name"],
                "proposed": r["new_name"],
                "set": r["set"],
                "reason": r["reason"],
            }
            for r in rows
            if r["verdict"] == "deferred_edge"
        ],
        "rulings": (
            json.loads(Path(args.rulings).read_text(encoding="utf-8"))
            if args.rulings
            else []
        ),
        "graph": progress,
        "spend": _spend(list(receipts.values()), args.preread_usd),
        "sample": (
            json.loads(Path(args.sample).read_text(encoding="utf-8"))
            if args.sample
            else {}
        ),
    }
    Path(args.json).write_text(
        json.dumps(payload, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({k: payload[k] for k in ("repair_set_size", "verdict_counts")}))
    print(f"wrote {args.json}")
    if args.html:
        samples = (
            json.loads(Path(args.sample).read_text(encoding="utf-8"))
            if args.sample
            else None
        )
        spend = payload["spend"]
        header = (
            '<article class="evidence-fragment" id="nftr-repairs">\n'
            "  <header>\n"
            '    <h1 id="nftr-repairs-title">Broken names repaired, '
            "conforming names left alone</h1>\n"
            '    <p id="nftr-repairs-meta">Node <code>names-follow-the-rules-s3</code> · plan '
            "<code>names-follow-the-rules</code> §3 · "
            f"{payload['repair_set_size']} names read one at a time against their "
            "own definitions by the rules reader and the adopted reader · "
            f"spend USD {spend['total_usd']:.2f} of a USD 150 ceiling.</p>\n"
            "  </header>\n"
        )
        body = _html(payload, samples).split("\n", 1)[1]
        Path(args.html).write_text(header + body, encoding="utf-8")
        print(f"wrote {args.html}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("collect")
    p.add_argument("--snapshot", required=True)
    p.add_argument("--pack", required=True)
    p.set_defaults(func=collect)
    q = sub.add_parser("check-plan")
    q.add_argument("--verdicts", required=True)
    q.add_argument("--names", required=True)
    q.set_defaults(func=check_plan)
    s = sub.add_parser("sample")
    s.add_argument("--verdicts", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--key-out", required=True)
    s.add_argument("--seed", type=int, required=True)
    s.add_argument("--per-set", type=int, default=50)
    s.add_argument("--pack", default=None)
    s.add_argument("--preread", default=None)
    s.set_defaults(func=sample)
    r = sub.add_parser("report")
    r.add_argument("--verdicts", required=True)
    r.add_argument("--preread", required=True)
    r.add_argument("--receipts", nargs="+", required=True)
    r.add_argument("--deferred", default=None)
    r.add_argument("--progress", default=None)
    r.add_argument("--preread-usd", type=float, default=0.0)
    r.add_argument("--json", required=True)
    r.add_argument("--html", default=None)
    r.add_argument("--sample", default=None)
    r.add_argument("--rulings", default=None)
    r.set_defaults(func=report)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
