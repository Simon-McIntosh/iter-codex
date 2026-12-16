"""Re-derive every claim the seat triage makes from the tree it was written against.

Each check recomputes a fact the triage asserts. A check that finds the opposite
of what the triage says prints FAIL and the run exits non-zero, so the record
cannot claim a disposition the tree does not support.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
FRAGMENTS = ROOT / "docs/evidence/fragments/sn-full-dd-continuation"
TRIAGE = Path(os.environ.get("SEAT_TRIAGE", FRAGMENTS / "seat-triage.json"))
SEATS = FRAGMENTS / "judgment-seats.json"

failures: list[str] = []


def check(label: str, ok: bool, detail: str) -> None:
    print(f"{label}: {'ok' if ok else 'FAIL'} — {detail}")
    if not ok:
        failures.append(label)


def main() -> int:
    revision = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    print(f"revision={revision}")
    print(f"tree={ROOT}")

    triage = json.loads(TRIAGE.read_text())
    seats = json.loads(SEATS.read_text())

    shortfalls = {row["entry"] for row in seats["shortfalls"]}
    entries = triage["entries"]
    ids = [entry["entry"] for entry in entries]

    check(
        "every shortfall has exactly one entry",
        len(ids) == len(set(ids)) and set(ids) == shortfalls,
        f"shortfalls={len(shortfalls)} entries={len(ids)} "
        f"missing={sorted(shortfalls - set(ids))} extra={sorted(set(ids) - shortfalls)}",
    )

    endings = [entry["ending"] for entry in entries]
    counts = {key: endings.count(key) for key in ("a", "b", "c")}
    check(
        "the recorded counts match the entries",
        counts
        == {
            "a": triage["counts"]["a_fit"],
            "b": triage["counts"]["b_merge"],
            "c": triage["counts"]["c_exempt_or_remove"],
        },
        f"derived={counts} recorded={triage['counts']}",
    )

    check(
        "every b entry names the seat it merges into",
        all(entry.get("merge_into") for entry in entries if entry["ending"] == "b"),
        ", ".join(
            f"{entry['entry']}->{entry.get('merge_into')}"
            for entry in entries
            if entry["ending"] == "b"
        ),
    )

    fitted_here = [
        entry
        for entry in entries
        if entry["ending"] == "a" and not entry.get("landed_in")
    ]
    check(
        "every a entry fitted in this section carries a labelled-set size and a cost",
        all(
            entry.get("labelled_set", {}).get("size", 0) > 0
            and entry.get("labelled_set", {}).get("cost_usd_estimate") is not None
            for entry in fitted_here
        ),
        ", ".join(
            f"{entry['entry']} n={entry['labelled_set']['size']}"
            for entry in fitted_here
        ),
    )
    landed = [entry for entry in entries if entry.get("landed_in")]
    check(
        "every landed a entry names the commit and the configuration it landed with",
        all(
            entry["ending"] == "a" and entry.get("landed_measurement")
            for entry in landed
        )
        and len(landed) == triage["totals"]["a_entries_landed_in_main"],
        ", ".join(f"{entry['entry']}@{entry['landed_in']}" for entry in landed),
    )

    labelled_total = sum(entry["labelled_set"]["size"] for entry in fitted_here)
    check(
        "the a-entry labelled items sum to the recorded total",
        labelled_total == triage["totals"]["a_labelled_items"],
        f"derived={labelled_total} recorded={triage['totals']['a_labelled_items']}",
    )

    effort_total = sum(entry["effort_hours"] for entry in entries)
    check(
        "the effort hours sum to the recorded total",
        abs(effort_total - triage["totals"]["effort_hours"]) < 1e-9,
        f"derived={effort_total} recorded={triage['totals']['effort_hours']}",
    )

    cost_total = sum(
        entry.get("labelled_set", {}).get("cost_usd_estimate") or 0.0
        for entry in entries
    )
    check(
        "the model-spend estimate is inside the section ceiling",
        cost_total < triage["section_spend_ceiling_usd"],
        f"estimate={round(cost_total, 2)} ceiling={triage['section_spend_ceiling_usd']}",
    )

    worklist = ROOT / "iter_codex/standard_names/near_duplicates.py"
    worklist_source = worklist.read_text(encoding="utf-8")
    check(
        "the near-duplicate worklist asks the delivered detector's question",
        worklist.exists()
        and (ROOT / "tests/standard_names/test_near_duplicate_worklist.py").exists()
        and "from iter_codex.standard_names.duplicate_detection import"
        in worklist_source
        and "await judge_pairs(records" in worklist_source
        and "DETECTION.cosine_gate" in worklist_source,
        f"module={worklist.exists()} detector_wired={'judge_pairs' in worklist_source}",
    )

    receipt_readers = (
        subprocess.run(
            ["rg", "-n", "ReceiptUnavailable|_read_json", str(ROOT / "iter_codex")],
            capture_output=True,
            text=True,
        )
        .stdout.strip()
        .splitlines()
    )
    outside_definition = [
        line for line in receipt_readers if "cascade_calibration.py" not in line
    ]
    check(
        "nothing reads the cascade calibration receipts",
        not outside_definition,
        f"referencing lines outside the module={len(outside_definition)}",
    )
    dead_path = Path(
        "/home/ITER/mcintos/.config/reckon/crew/runs/"
        "r-20261016T101231058904-srtj-evidence-supply/evidence-decisions.jsonl"
    )
    check(
        "the cascade receipt path named in the calibration is absent",
        not dead_path.exists(),
        f"{dead_path} exists={dead_path.exists()}",
    )

    thresholds = json.loads(
        (ROOT / "iter_codex/standard_names/review/cascade_thresholds.json").read_text()
    )
    check(
        "the cascade calibration records no rules version and no question digest",
        not any(
            "rules_version" in section
            for section in (thresholds["name"], thresholds["docs"])
        )
        and not any(
            "question_sha256" in section
            for section in (thresholds["name"], thresholds["docs"])
        ),
        "name and docs sections carry neither key",
    )

    from iter_codex.standard_names.defaults import DEFAULT_MIN_SCORE
    from iter_codex.standard_names.review.cascade import (
        reader_decision_score,
        reader_refuses,
    )

    bar = 0.17218027452442722
    at_bar_score = reader_decision_score(
        bar, threshold=bar, min_score=DEFAULT_MIN_SCORE
    )
    refuses = reader_refuses(bar, bar)
    print(
        f"boundary_at_bar: refuses={refuses} score={at_bar_score!r} "
        f"accepted={at_bar_score >= DEFAULT_MIN_SCORE}"
    )
    check(
        "the acceptance boundary agrees at exactly the bar",
        refuses and at_bar_score < DEFAULT_MIN_SCORE,
        "the seat and the acceptance path both refuse the same probability; the "
        "disagreement the triage recorded was repaired with the name-review seat",
    )

    def capped(probability: float, *, threshold: float, min_score: float) -> float:
        if probability >= threshold:
            return min(
                min_score
                - (min_score - 0.5) * ((probability - threshold) / (1.0 - threshold)),
                math.nextafter(min_score, 0.0),
            )
        return min_score + (1.0 - min_score) * (1.0 - probability / threshold)

    fixed_at_bar = capped(bar, threshold=bar, min_score=DEFAULT_MIN_SCORE)
    below = capped(bar - 1e-9, threshold=bar, min_score=DEFAULT_MIN_SCORE)
    above = capped(bar + 1e-9, threshold=bar, min_score=DEFAULT_MIN_SCORE)
    print(
        f"proposed_at_bar: refuses={reader_refuses(bar, bar)} "
        f"score={fixed_at_bar!r} accepted={fixed_at_bar >= DEFAULT_MIN_SCORE}"
    )
    check(
        "the proposed cap refuses at the bar and leaves both sides unchanged",
        fixed_at_bar < DEFAULT_MIN_SCORE
        and below >= DEFAULT_MIN_SCORE
        and above < DEFAULT_MIN_SCORE
        and abs(
            below
            - reader_decision_score(
                bar - 1e-9, threshold=bar, min_score=DEFAULT_MIN_SCORE
            )
        )
        < 1e-15
        and abs(
            above
            - reader_decision_score(
                bar + 1e-9, threshold=bar, min_score=DEFAULT_MIN_SCORE
            )
        )
        < 1e-15,
        f"at_bar={fixed_at_bar!r} below={below!r} above={above!r}",
    )

    print(f"failures={len(failures)}")
    if failures:
        print("FAILED: " + ", ".join(failures))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
