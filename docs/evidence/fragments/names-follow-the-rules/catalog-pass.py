"""Read the live catalog with the two name readers, and measure the repair pass.

The evidence driver for the whole-catalog pass. It draws no hand sample: the
section's measure is the two readers' own agreement and the paired change in
the catalog's break share, not agreement with a coordinating-session read.

Stages, each writing into the reader's run directory so a restart resumes:

    uv run python docs/evidence/fragments/names-follow-the-rules/catalog-pass.py \
        --pull --rows live-names.jsonl --calibrate calib.json

    uv run python docs/evidence/fragments/names-follow-the-rules/catalog-pass.py \
        --rows live-names.jsonl --read before \
        --checkpoint-prefix read-before --read-record readings-before.json

    uv run python docs/evidence/fragments/names-follow-the-rules/catalog-pass.py \
        --rows live-names-after.jsonl --read after \
        --checkpoint-prefix read-after --read-record readings-after.json

    uv run python docs/evidence/fragments/names-follow-the-rules/catalog-pass.py \
        --rows live-names.jsonl --report catalog-pass.json --html catalog-pass.html \
        --before readings-before.json --after readings-after.json \
        --repairs repairs-record.json

``--rows`` is the snapshot written to the reader's run directory rather than the
repository, because it carries every definition at full length. ``--pull`` reads
the live names once from the graph and writes the snapshot; it is the only graph
touch and it writes nothing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path

from iter_codex.standard_names.benchmark import wilson_interval

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

FRAGMENTS = REPO_ROOT / "docs/evidence/fragments"
PACKET = FRAGMENTS / "sn-case-file-generation/benchmark-second-round-packet.jsonl"
INCUMBENTS = (
    FRAGMENTS / "sn-case-file-generation/incumbent-failures-under-codified-rules.json"
)
ADOPTED_SCORE = FRAGMENTS / "names-follow-the-rules/adopted-reader-score.json"
CEILING_USD = 80.0
FLOOR_REAL = 15
FLOOR_NOT = 2


def rules_version() -> str:
    from iter_codex.standard_names.name_reading import rules_version as v

    return v()


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def pull_rows() -> list[dict]:
    from iter_codex.standard_names.audits import live_name_rows

    return live_name_rows()


def population_digest(rows: list[dict]) -> str:
    names = sorted(str(row.get("sn_id") or row.get("name")) for row in rows)
    return hashlib.sha256("\n".join(names).encode()).hexdigest()


# ---------------------------------------------------------------- calibration


def _packet_by_name() -> dict[str, dict]:
    out: dict[str, dict] = {}
    for row in read_jsonl(PACKET):
        row = dict(row)
        row["sn_id"] = row.get("name")
        out[str(row["name"])] = row
    return out


def calibrate(rows: list[dict], out_path: Path) -> int:
    from iter_codex.standard_names.audits import build_rules_read
    from iter_codex.standard_names.name_reading import (
        ADOPTED_SEAT,
        MODEL_SEAT,
        adopted_threshold,
        build_adopted_read,
        build_model_read,
    )

    version = rules_version()
    incumbents = json.loads(INCUMBENTS.read_text(encoding="utf-8"))
    by_name = {str(row.get("sn_id")): row for row in rows}
    packet = _packet_by_name()

    def row_for(name: str) -> dict | None:
        return by_name.get(name) or packet.get(name)

    real = [r for r in incumbents["real_defects"] if row_for(r["member"])]
    not_defects = [
        r for r in incumbents["not_defects_under_the_rules"] if row_for(r["member"])
    ]
    unresolved = sorted(
        {
            r["member"]
            for r in incumbents["real_defects"]
            + incumbents["not_defects_under_the_rules"]
        }
        - {r["member"] for r in real}
        - {r["member"] for r in not_defects}
    )

    floor_rows = [row_for(r["member"]) for r in real + not_defects]
    floor_rows = [row for row in floor_rows if row]
    # The string reader's one-name findings are catalog-wide (a duplicate is a
    # duplicate of a live sibling), so it reads the live population with the
    # retired incumbents added back, and the floor is looked up in that read.
    live_ids = {str(row.get("sn_id")) for row in rows}
    string_population = list(rows) + [
        row for name, row in packet.items() if name not in live_ids
    ]
    string_read = build_rules_read(string_population, version)
    string_by = {state.sn_id: state for state in string_read.states}
    chat = build_model_read(floor_rows, workers=8)
    chat_by = {state.sn_id: state for state in chat.states}
    whole = build_adopted_read(floor_rows, workers=8)
    whole_by = {state.sn_id: state for state in whole.states}

    def floor(decide) -> dict:
        hit = [r["member"] for r in real if decide(r["member"])]
        false = [r["member"] for r in not_defects if decide(r["member"])]
        return {
            "real_flagged": len(hit),
            "real_total": len(real),
            "not_defects_flagged": len(false),
            "not_defects_total": len(not_defects),
            "missed_real": sorted({r["member"] for r in real} - set(hit)),
            "false_alarms": sorted(false),
            "met": len(hit) >= FLOOR_REAL and len(false) <= FLOOR_NOT,
        }

    def is_break(state) -> bool:
        return state is not None and state.result == "breaks_a_rule"

    payload = {
        "node": "names-follow-the-rules-s8",
        "rules_version": version,
        "adopted_seat": ADOPTED_SEAT,
        "model_seat": MODEL_SEAT,
        "threshold": adopted_threshold(),
        "detection_floor": {
            "chat": floor(lambda name: is_break(chat_by.get(name))),
            "whole_rule": floor(lambda name: is_break(whole_by.get(name))),
            "string": floor(lambda name: is_break(string_by.get(name))),
        },
        "incumbents_unresolved": unresolved,
        "spend_usd": round(chat.usd + whole.usd, 6),
    }

    # The adopted reader's threshold was fixed on the question this file
    # renders; a ruling that raises the version asks a different question, so
    # its operating point is re-checked on the labelled development and
    # holdout names before the threshold is used to read the catalog.
    prior = json.loads(ADOPTED_SCORE.read_text(encoding="utf-8"))
    labelled = [r for r in prior.get("readings", []) if r.get("name")]
    labelled_rows = [row_for(r["name"]) for r in labelled]
    keep = [
        (r, row)
        for r, row in zip(labelled, labelled_rows, strict=True)
        if row is not None
    ]
    score_rows = [row for _, row in keep]
    labels = [int(r["label"]) for r, _ in keep]
    splits = [str(r.get("split")) for r, _ in keep]
    rescore = build_adopted_read(score_rows, workers=8)
    prob_by = {state.sn_id: state.probability for state in rescore.states}
    thr = adopted_threshold()

    def score(keep_mask: list[bool]) -> dict:
        tp = tn = fp = fn = 0
        for i, (name, label) in enumerate(
            zip([str(row["sn_id"]) for row in score_rows], labels, strict=True)
        ):
            if not keep_mask[i]:
                continue
            p = prob_by.get(name)
            if p is None:
                continue
            called = 1 if p >= thr else 0
            if label and called:
                tp += 1
            elif label and not called:
                fn += 1
            elif not label and called:
                fp += 1
            else:
                tn += 1
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        specificity = tn / (tn + fp) if (tn + fp) else 0.0
        return {
            "recall": {"count": tp, "total": tp + fn, "rate": round(recall, 4)},
            "specificity": {
                "count": tn,
                "total": tn + fp,
                "rate": round(specificity, 4),
            },
            "false_alarm": {
                "count": fp,
                "total": tn + fp,
                "rate": round(fp / (tn + fp), 4) if (tn + fp) else 0.0,
            },
        }

    dev_mask = [s == "development" for s in splits]
    hold_mask = [s == "holdout" for s in splits]
    payload["adopted_at_version"] = {
        "threshold": thr,
        "scored": len(score_rows),
        "missing": len(labelled) - len(score_rows),
        "development": score(dev_mask),
        "holdout": score(hold_mask),
        "prior_at_3_12": prior.get("forward"),
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload["detection_floor"], indent=2))
    print(
        "adopted holdout recall {count}/{total} = {rate}, specificity {c}/{t}".format(
            count=payload["adopted_at_version"]["holdout"]["recall"]["count"],
            total=payload["adopted_at_version"]["holdout"]["recall"]["total"],
            rate=payload["adopted_at_version"]["holdout"]["recall"]["rate"],
            c=payload["adopted_at_version"]["holdout"]["specificity"]["count"],
            t=payload["adopted_at_version"]["holdout"]["specificity"]["total"],
        )
    )
    return 0


# ---------------------------------------------------------------------- reads


def _reading(path: Path) -> dict:
    states = {str(r["name"]): r for r in read_jsonl(path)}
    return states


def read_stage(rows: list[dict], stage: str, prefix: str, out_path: Path) -> int:
    from iter_codex.standard_names.audits import build_rules_read
    from iter_codex.standard_names.name_reading import (
        adopted_threshold,
        build_adopted_read,
        build_model_read,
    )

    version = rules_version()
    chat_path = out_path.parent / f"{prefix}-chat.jsonl"
    whole_path = out_path.parent / f"{prefix}-whole.jsonl"
    chat = build_model_read(rows, workers=16, checkpoint=chat_path)
    whole = build_adopted_read(rows, workers=12, checkpoint=whole_path)
    string = build_rules_read(rows, version)
    chat_by = {s.sn_id: s for s in chat.states}
    whole_by = {s.sn_id: s for s in whole.states}
    string_by = {s.sn_id: s for s in string.states}
    names = sorted(str(row.get("sn_id")) for row in rows)
    records = []
    for name in names:
        c = chat_by.get(name)
        w = whole_by.get(name)
        s = string_by.get(name)
        records.append(
            {
                "name": name,
                "chat": c.result if c else None,
                "chat_rule": c.rule if c else None,
                "chat_string_rules": list(c.string_rules) if c else [],
                "chat_usd": c.usd if c else 0.0,
                "whole": w.result if w else None,
                "whole_rule": w.rule if w else None,
                "whole_probability": w.probability if w else None,
                "whole_words": list(w.words) if w else [],
                "whole_evidence": w.evidence if w else None,
                "whole_usd": w.usd if w else 0.0,
                "string": s.result if s else None,
                "string_rules": list(s.breaking_rules) if s else [],
                "string_findings": [f.as_dict() for f in s.findings] if s else [],
                "rules_version": version,
            }
        )
    payload = {
        "stage": stage,
        "rules_version": version,
        "population": {
            "live_names": len(records),
            "digest_sha256": population_digest(rows),
        },
        "threshold": adopted_threshold(),
        "chat_usd": round(sum(r["chat_usd"] for r in records), 6),
        "whole_usd": round(sum(r["whole_usd"] for r in records), 6),
        "rows": records,
    }
    summary(payload)
    out_path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    return 0


def summary(payload: dict) -> None:
    rows = payload["rows"]
    for reader in ("chat", "whole", "string"):
        breaks = sum(1 for r in rows if r[reader] == "breaks_a_rule")
        n = len(rows)
        print(reader, breaks, n, round(breaks / n, 4), wilson_interval(breaks, n))
    both = sum(
        1
        for r in rows
        if r["chat"] == "breaks_a_rule" and r["whole"] == "breaks_a_rule"
    )
    either = sum(1 for r in rows if "breaks_a_rule" in (r["chat"], r["whole"]))
    disagree = sum(
        1
        for r in rows
        if (r["chat"] == "breaks_a_rule") != (r["whole"] == "breaks_a_rule")
    )
    print(
        "both flagged",
        both,
        "either",
        either,
        "disagree",
        disagree,
        round(disagree / len(rows), 4),
    )


# ---------------------------------------------------------------- the measure


def break_share(rows: list[dict], reader: str) -> dict:
    breaks = sum(1 for row in rows if row.get(reader) == "breaks_a_rule")
    lo, hi = wilson_interval(breaks, len(rows))
    return {
        "breaks": breaks,
        "names": len(rows),
        "share": round(breaks / len(rows), 4) if rows else None,
        "wilson_95": [round(lo, 4), round(hi, 4)],
    }


def reader_agreement(rows: list[dict]) -> dict:
    both = sum(
        1
        for row in rows
        if row.get("chat") == "breaks_a_rule" and row.get("whole") == "breaks_a_rule"
    )
    either = sum(
        1 for row in rows if "breaks_a_rule" in (row.get("chat"), row.get("whole"))
    )
    disagree = sum(
        1
        for row in rows
        if (row.get("chat") == "breaks_a_rule") != (row.get("whole") == "breaks_a_rule")
    )
    return {
        "both_flagged": both,
        "either_flagged": either,
        "disagreements": disagree,
        "disagreement_share": round(disagree / len(rows), 4) if rows else None,
        "within_fifteen_percent": disagree <= 0.15 * len(rows),
    }


def paired_measure(
    pairs: list[tuple[dict, dict]],
    predicate,  # noqa: ANN001 - a per-row predicate
    *,
    draws: int = 10000,
    seed: int = 20261207,
) -> dict:
    """Paired change in a name-level rate, with a bootstrap interval.

    ``pairs`` matches each before-row to the row that carries the same
    quantity after the pass: the successor for a renamed name; the same name
    for an untouched one. Resampling pairs keeps that matching intact, so the
    interval is on the paired difference rather than on two independent
    proportions.
    """
    before = [1 if predicate(b) else 0 for b, _ in pairs]
    after = [1 if predicate(a) else 0 for _, a in pairs]
    total = len(pairs)
    if total == 0:
        return {"pairs": 0}
    observed = (sum(after) - sum(before)) / total
    rng = random.Random(seed)
    diffs: list[float] = []
    for _ in range(draws):
        idx = [rng.randrange(total) for _ in range(total)]
        diffs.append((sum(after[i] for i in idx) - sum(before[i] for i in idx)) / total)
    diffs.sort()
    lo = diffs[int(0.025 * draws)]
    hi = diffs[int(0.975 * draws) - 1]
    return {
        "pairs": total,
        "before_breaks": sum(before),
        "after_breaks": sum(after),
        "difference": round(observed, 4),
        "bootstrap_95": [round(lo, 4), round(hi, 4)],
        "excludes_zero": lo > 0 or hi < 0,
    }


def _reader_predicate(reader: str):
    def is_break(row: dict) -> bool:
        return row.get(reader) == "breaks_a_rule"

    is_break.__name__ = f"{reader}_break"
    return is_break


def _either_predicate(row: dict) -> bool:
    return "breaks_a_rule" in (row.get("chat"), row.get("whole"))


def matched_pairs(
    before_rows: list[dict],
    after_by_name: dict[str, dict],
    renamed: dict[str, str],
) -> list[tuple[dict, dict, str]]:
    out: list[tuple[dict, dict, str]] = []
    for row in before_rows:
        name = str(row["name"])
        successor = renamed.get(name, name)
        after = after_by_name.get(successor)
        if after is not None:
            out.append((row, after))
    return out


def report(
    before_path: Path,
    after_path: Path,
    repairs_path: Path,
    out_path: Path,
    families_path: Path | None = None,
) -> int:
    before = json.loads(before_path.read_text(encoding="utf-8"))
    after = json.loads(after_path.read_text(encoding="utf-8"))
    repairs = json.loads(repairs_path.read_text(encoding="utf-8"))
    before_rows = before["rows"]
    after_rows = after["rows"]
    after_by = {str(row["name"]): row for row in after_rows}
    renamed = {
        str(row["from"]): str(row["to"])
        for row in repairs["repairs"]
        if row.get("applied")
    }
    pairs = matched_pairs(before_rows, after_by, renamed)
    before_ids = {str(row["name"]) for row in before_rows}
    after_ids = set(after_by)
    unmatched_before = sorted(before_ids - {str(b["name"]) for b, _ in pairs})
    arrived_after = sorted(after_ids - {str(a["name"]) for _, a in pairs})

    treated = [pair for pair in pairs if pair[0]["name"] in repairs_flagged(repairs)]
    untouched = [
        pair for pair in pairs if pair[0]["name"] not in repairs_flagged(repairs)
    ]
    families = (
        json.loads(families_path.read_text(encoding="utf-8")).get("families", [])
        if families_path is not None
        else []
    )

    payload = {
        "node": "names-follow-the-rules-s8",
        "rules_version": before.get("rules_version"),
        "threshold": before.get("threshold"),
        "population": {
            "before": before.get("population"),
            "after": after.get("population"),
            "matched_pairs": len(pairs),
            "unmatched_before": len(unmatched_before),
            "arrived_after": len(arrived_after),
            "unmatched_before_names": unmatched_before,
            "arrived_after_names": arrived_after,
        },
        "before": {
            "chat": break_share(before_rows, "chat"),
            "whole": break_share(before_rows, "whole"),
            "string": break_share(before_rows, "string"),
            "agreement": reader_agreement(before_rows),
        },
        "after": {
            "chat": break_share(after_rows, "chat"),
            "whole": break_share(after_rows, "whole"),
            "string": break_share(after_rows, "string"),
            "agreement": reader_agreement(after_rows),
        },
        "paired_difference": {
            "all_names": _paired_all(pairs),
            "repaired_names": _paired_all(treated),
            "untouched_names": _paired_all(untouched),
        },
        "family_audit": family_audit(before_rows, after_rows, families),
        "repairs": repairs,
        "families": families,
        "spend_usd": round(
            float(before.get("chat_usd") or 0)
            + float(before.get("whole_usd") or 0)
            + float(after.get("chat_usd") or 0)
            + float(after.get("whole_usd") or 0)
            + float(repairs.get("spend_usd") or 0),
            4,
        ),
    }
    payload["spend_within_ceiling"] = payload["spend_usd"] <= CEILING_USD
    out_path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "before": payload["before"]["chat"]["share"],
                "after": payload["after"]["chat"]["share"],
                "paired_all": payload["paired_difference"]["all_names"][
                    "either_reader"
                ],
                "paired_untouched": payload["paired_difference"]["untouched_names"][
                    "either_reader"
                ],
                "paired_repaired": payload["paired_difference"]["repaired_names"][
                    "either_reader"
                ],
                "spend_usd": payload["spend_usd"],
            },
            indent=1,
        )
    )
    return 0


FAMILY_SPECIES_FALLBACK = (
    "argon",
    "carbon",
    "iron",
    "krypton",
    "nitrogen",
    "oxygen",
    "tungsten",
)


def _species_tokens(families: list[dict]) -> list[str]:
    species = {str(family["species"]) for family in families}
    species.update(FAMILY_SPECIES_FALLBACK)
    return sorted(species, key=len, reverse=True)


def _species_of(name: str, tokens: list[str]) -> str | None:
    for token in tokens:
        if re.search(rf"(^|_){re.escape(token)}(_|$)", name):
            return token
    return None


def physical_base(name: str) -> str | None:
    """The grammar's physical base for *name*, or ``None`` when it will not parse.

    A substring test cannot tell a species number density from a power or torque
    density, and a convection velocity is a different quantity from a particle
    velocity. The parser names the base the rule is written against.
    """
    try:
        from imas_standard_names.grammar import parse_standard_name

        parsed = parse_standard_name(name)
    except Exception:
        return None
    base = getattr(parsed, "physical_base", None)
    return str(base) if base else None


NUMBER_BASES = frozenset({"density", "velocity"})


def family_audit(
    before_rows: list[dict],
    after_rows: list[dict],
    families: list[dict],
) -> dict:
    """Count each species family's density and velocity names by spelling class.

    The ruling makes the ion class mandatory only for a name that counts
    particles of one species, so the audit is restricted to names whose
    grammar base is a number density or a particle velocity. A name carries the
    class when it names the species and ``ion`` as adjacent tokens. The longest
    species token wins, so a deuterium-tritium name is not counted under
    deuterium. A species name the grammar will not parse is listed rather than
    silently counted or dropped.
    """
    tokens = _species_tokens(families)

    def classify(
        rows: list[dict],
    ) -> tuple[dict[str, dict[str, list[str]]], list[str]]:
        out: dict[str, dict[str, list[str]]] = {}
        unparsed: list[str] = []
        for row in rows:
            name = str(row["name"])
            species = _species_of(name, tokens)
            if species is None:
                continue
            base = physical_base(name)
            if base is None:
                unparsed.append(name)
                continue
            if base not in NUMBER_BASES:
                continue
            carries = re.search(rf"(^|_){re.escape(species)}_ion(_|$)", name)
            entry = out.setdefault(species, {"bare": [], "ion_class": []})
            entry["ion_class" if carries else "bare"].append(name)
        return out, unparsed

    before, unparsed_before = classify(before_rows)
    after, unparsed_after = classify(after_rows)
    rows = []
    for species in sorted(set(before) | set(after)):
        old = before.get(species, {"bare": [], "ion_class": []})
        new = after.get(species, {"bare": [], "ion_class": []})
        rows.append(
            {
                "species": species,
                "bare_before": len(old["bare"]),
                "bare_after": len(new["bare"]),
                "ion_class_before": len(old["ion_class"]),
                "ion_class_after": len(new["ion_class"]),
                "bare_names_after": sorted(new["bare"]),
                "bare_removed": sorted(set(old["bare"]) - set(new["bare"])),
                "bare_added": sorted(set(new["bare"]) - set(old["bare"])),
            }
        )
    return {
        "selection": (
            "the grammar's physical base is density or velocity, parsed from the name"
        ),
        "totals": {
            "bare_before": sum(row["bare_before"] for row in rows),
            "bare_after": sum(row["bare_after"] for row in rows),
            "ion_class_before": sum(row["ion_class_before"] for row in rows),
            "ion_class_after": sum(row["ion_class_after"] for row in rows),
        },
        "unparsed_names": sorted(set(unparsed_before) | set(unparsed_after)),
        "families": rows,
    }


def _paired_all(pairs: list[tuple[dict, dict]]) -> dict:
    return {
        "chat": paired_measure(pairs, _reader_predicate("chat")),
        "whole": paired_measure(pairs, _reader_predicate("whole")),
        "either_reader": paired_measure(pairs, _either_predicate),
    }


def repairs_flagged(repairs: dict) -> set[str]:
    """Every name the pass treated, directly or through its family.

    A parent whose flag reports that no child carries its words moves when the
    family rename edits the child, so the parent is treated even though its own
    spelling is left alone.
    """
    direct = {
        str(row["from"]) for row in repairs.get("repairs", []) if row.get("applied")
    }
    family = {str(row["name"]) for row in repairs.get("family_effect", [])}
    return direct | family


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pull", action="store_true")
    parser.add_argument("--rows", type=Path)
    parser.add_argument("--calibrate", type=Path)
    parser.add_argument("--read", choices=["before", "after"])
    parser.add_argument("--checkpoint-prefix")
    parser.add_argument("--read-record", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--repairs", type=Path)
    parser.add_argument("--before", type=Path)
    parser.add_argument("--after", type=Path)
    parser.add_argument("--families", type=Path)
    args = parser.parse_args(argv)

    if args.pull:
        rows = pull_rows()
        assert args.rows is not None
        write_jsonl(args.rows, rows)
        print("pulled", len(rows), "rows to", args.rows)
        return 0
    if args.calibrate:
        rows = read_jsonl(args.rows)
        return calibrate(rows, args.calibrate)
    if args.read:
        rows = read_jsonl(args.rows)
        assert args.checkpoint_prefix and args.read_record
        return read_stage(rows, args.read, args.checkpoint_prefix, args.read_record)
    if args.report:
        assert args.before and args.after and args.repairs
        return report(args.before, args.after, args.repairs, args.report, args.families)
    parser.error("nothing to do")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
