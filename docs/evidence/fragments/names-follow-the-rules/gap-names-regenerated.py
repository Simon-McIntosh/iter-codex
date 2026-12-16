"""Read the flagged-remainder gap names before and after regeneration.

The population is the 63 names the imas-standard-names decision record gives a
decided spelling (37 whose spelling differs from the live id, 26 already at
it), plus a deterministic sample of accepted names this section does not
touch, which is the negative control. Each arm reads every name once with both
adopted readers at one rules version: the chat seat and the whole-rule seat.

Arms are keyed by the settled decision, so the same key names a row before and
after its spelling changes.
"""

from __future__ import annotations

import argparse
import json
import random
from datetime import UTC, datetime
from pathlib import Path

DECISIONS = Path(
    "/home/ITER/mcintos/Code/imas-standard-names/docs/evidence/"
    "vocabulary-for-the-flagged-remainder/decisions.json"
)
CONTROL_SEED = 20261216
CONTROL_SIZE = 40


def population() -> list[dict]:
    record = json.loads(DECISIONS.read_text())
    rows: list[dict] = []
    for decision in record["decisions"]:
        if str(decision["id"]).startswith("planted"):
            continue
        for entry in decision.get("names") or []:
            rows.append(
                {
                    "key": entry["name"],
                    "decision": decision["id"],
                    "outcome": decision["outcome"],
                    "before_name": entry["name"],
                    "after_name": entry.get("spelling") or entry["name"],
                    "decided_spelling": bool(entry.get("spelling")),
                }
            )
    return rows


def control_keys(gc, exclude: set[str], size: int = CONTROL_SIZE) -> list[str]:
    rows = list(
        gc.query(
            "MATCH (sn:StandardName) WHERE sn.name_stage = 'accepted' "
            "AND sn.validation_status = 'valid' RETURN sn.id AS id ORDER BY id"
        )
    )
    ids = [str(row["id"]) for row in rows if str(row["id"]) not in exclude]
    rng = random.Random(CONTROL_SEED)
    return sorted(rng.sample(ids, min(size, len(ids))))


def live_rows_for(
    gc, ids: list[str], stages: frozenset[str] | None = None
) -> dict[str, dict]:
    from iter_codex.standard_names.audits import live_name_rows
    from iter_codex.standard_names.domain_audit import LIVE_NAME_STAGES

    wanted = set(ids)
    allowed = stages or LIVE_NAME_STAGES
    return {
        str(row["sn_id"]): row
        for row in live_name_rows(gc, stages=sorted(allowed))
        if str(row["sn_id"]) in wanted and row["name_stage"] in allowed
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", required=True, choices=("before", "after"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0, help="smoke-test only")
    parser.add_argument(
        "--controls-from",
        type=Path,
        default=None,
        help="reuse the control ids recorded by an earlier arm, so a sample drawn "
        "from a catalog that has changed since still names the same names",
    )
    args = parser.parse_args()

    from iter_codex.graph.client import GraphClient
    from iter_codex.standard_names import name_reading

    entry_rows = population()
    decided = [row for row in entry_rows if row["decided_spelling"]]
    if args.limit:
        decided = decided[: args.limit]
    keys = {row["key"] for row in entry_rows}

    with GraphClient() as gc:
        if args.controls_from:
            prior = json.loads(args.controls_from.read_text())
            controls = sorted(
                {
                    row["key"]
                    for row in prior["records"]
                    if row.get("group") == "control"
                }
            )
        else:
            controls = control_keys(gc, keys)
        if args.arm == "before":
            targets = {row["key"]: row["before_name"] for row in decided}
        else:
            # A rename that landed moved the identity to its decided spelling; a
            # refine that landed on a different spelling moved it to that one; a
            # rename that did not land leaves the filed id in place. Read the
            # identity the graph now accepts, so the arm reports the name as it
            # stands rather than the spelling the record proposed.
            wanted = {
                row["key"]: (row["after_name"], row["before_name"]) for row in decided
            }
            candidates = sorted({name for pair in wanted.values() for name in pair})
            present = live_rows_for(gc, candidates)
            successors: dict[str, tuple[str, str]] = {}
            for row in gc.query(
                "MATCH (s:StandardName)-[:REFINED_FROM]->(o:StandardName) "
                "WHERE o.id IN $ids "
                "RETURN o.id AS old, s.id AS new, s.name_stage AS new_stage "
                "ORDER BY s.reviewed_name_at DESC",
                ids=candidates,
            ):
                successors.setdefault(
                    str(row["old"]), (str(row["new"]), row["new_stage"])
                )
            targets = {}
            for key, (after, before) in wanted.items():
                successor = successors.get(key)
                if successor is not None and successor[1] == "accepted":
                    targets[key] = successor[0]
                elif after in present:
                    targets[key] = after
                elif before in present:
                    targets[key] = before
                elif successor is not None and successor[0] in present:
                    targets[key] = successor[0]
                else:
                    targets[key] = after
        ids = sorted(set(targets.values()) | set(controls))
        rows = live_rows_for(gc, ids)
        # A name whose rename landed and whose replacement was then superseded
        # or exhausted has no live identity; the done-when still reads it after,
        # so the record that carries its definition is read where nothing live
        # holds that spelling.
        stranded = sorted(set(ids) - set(rows))
        if stranded:
            from iter_codex.standard_names.domain_audit import LIVE_NAME_STAGES

            rows |= live_rows_for(
                gc, stranded, stages=LIVE_NAME_STAGES | {"superseded", "exhausted"}
            )

    missing = sorted(set(ids) - set(rows))
    read_rows = [rows[i] for i in sorted(rows)]

    chat = name_reading.build_model_read(read_rows, workers=args.workers)
    whole = name_reading.build_adopted_read(read_rows, workers=args.workers)

    by_name_chat = {state.sn_id: state for state in chat.states}
    by_name_whole = {state.sn_id: state for state in whole.states}

    records = []
    for key, name in sorted(targets.items()):
        item = {
            "key": key,
            "arm_name": name,
            "group": "decided",
            "renamed": name != key,
        }
        if name in by_name_chat:
            item["chat"] = by_name_chat[name].to_dict()
        if name in by_name_whole:
            item["whole"] = by_name_whole[name].to_dict()
        records.append(item)
    for name in controls:
        item = {"key": name, "arm_name": name, "group": "control"}
        if name in by_name_chat:
            item["chat"] = by_name_chat[name].to_dict()
        if name in by_name_whole:
            item["whole"] = by_name_whole[name].to_dict()
        records.append(item)

    output = {
        "schema": "gap-names-reading/1",
        "node": "names-follow-the-rules-s14",
        "arm": args.arm,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "rules_version": name_reading.rules_version(),
        "seats": {
            "chat": {
                "model": name_reading.chat_seat().model,
                "threshold": name_reading.chat_seat().threshold,
            },
            "whole_rule": {
                "model": name_reading.whole_rule_seat().model,
                "threshold": name_reading.whole_rule_seat().threshold,
                "min_score": name_reading.whole_rule_seat().min_score,
            },
        },
        "population": {
            "decided": len(targets),
            "control": len(controls),
            "requested": len(ids),
            "missing": missing,
        },
        "spend_usd": {"chat": chat.usd, "whole_rule": whole.usd},
        "counts": {
            "chat": {"by_result": chat.counts_by_result()},
            "whole_rule": {"by_result": whole.counts_by_result()},
        },
        "records": records,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=1) + "\n")
    print(
        f"arm={output['arm']} rules={output['rules_version']} "
        f"decided={len(targets)} control={len(controls)} missing={len(missing)} "
        f"chat_usd={chat.usd:.4f} whole_usd={whole.usd:.4f}"
    )
    print("chat", output["counts"]["chat"]["by_result"])
    print("whole", output["counts"]["whole_rule"]["by_result"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
