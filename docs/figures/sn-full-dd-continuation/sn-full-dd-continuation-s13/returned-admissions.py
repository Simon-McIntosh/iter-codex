"""Draw what the restore returned and what it left closed.

Reads the record the restore wrote and the plan it was bound to. The left
panel counts the admissions returned by the ending that left them with
nothing, and the admissions kept because their attempt did return a
candidate. The right panel counts the names the documentation pool admits
before and after, read from the pool's own admission query at each step.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from iter_codex.plotting.style import (  # noqa: E402
    REFERENCE,
    SUBJECT,
    save_figure,
    use_style,
)

LABELS = {
    "provider_refusal": "provider refusal",
    "transport_failure": "transport failure",
    "spending_ceiling": "spending ceiling",
}


def _endings(record: dict) -> Counter:
    counts: Counter = Counter()
    for name in record.get("names") or []:
        for pool in (name.get("pools") or {}).values():
            for ending, value in (pool.get("unproduced_endings") or {}).items():
                counts[ending] += int(value)
    return counts


def _kept_closed(record: dict) -> int:
    return sum(
        int(entry.get("produced") or 0)
        for entry in record.get("names_closed_with_produced_attempts") or []
    )


def main(record_path: str, out_path: str) -> None:
    record = json.loads(Path(record_path).read_text())
    endings = _endings(record)
    kept = _kept_closed(record)

    use_style()
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(14, 7.2), gridspec_kw={"width_ratios": [1.4, 1]}
    )

    figure.subplots_adjust(left=0.17, right=0.99, top=0.86, bottom=0.13)

    # One colour for the whole panel: grey and blue mean before and after in
    # the right panel, so here the row label and the value label say which
    # admissions were returned and which were kept closed.
    rows = [(LABELS[key], endings.get(key, 0), "returned") for key in LABELS]
    rows.append(("candidate came back", kept, "kept closed"))
    names = [row[0] for row in rows]
    values = [row[1] for row in rows]
    bars = left.barh(range(len(rows)), values, color=SUBJECT, height=0.55)
    left.set_yticks(range(len(rows)), names)
    left.invert_yaxis()
    left.set_xlabel("documentation admissions")
    total = sum(values)
    for bar, value, (_name, _value, outcome) in zip(bars, values, rows, strict=True):
        left.text(
            value + total * 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"{value}  {outcome}",
            va="center",
            fontsize=14,
        )
    left.set_xlim(0, max(values) * 1.3)
    left.spines[["top", "right"]].set_visible(False)

    before = record.get("docs_pool_claimable_before") or {}
    after = record.get("docs_pool_claimable_after") or before
    pools = ["generate_docs", "refine_docs", "review_docs"]
    positions = list(range(len(pools)))
    top = max(
        max(before.get(pool, 0) for pool in pools),
        max(after.get(pool, 0) for pool in pools),
        1,
    )
    width = 0.34
    shift = width / 2 + 0.02
    right.bar(
        [position - shift for position in positions],
        [before.get(pool, 0) for pool in pools],
        width,
        color=REFERENCE,
        label="before the restore",
    )
    right.bar(
        [position + shift for position in positions],
        [after.get(pool, 0) for pool in pools],
        width,
        color=SUBJECT,
        label="after the restore",
    )
    for position, pool in zip(positions, pools, strict=True):
        pair = (before.get(pool, 0), after.get(pool, 0))
        if pair == (0, 0):
            # Two bars of no height carry one fact: say it once, in words.
            right.text(
                position,
                top * 0.015,
                "0 before\nand after",
                ha="center",
                va="bottom",
                fontsize=14,
            )
            continue
        for offset, value in ((-shift, pair[0]), (shift, pair[1])):
            right.text(
                position + offset,
                value + top * 0.015,
                f"{value}",
                ha="center",
                va="bottom",
                fontsize=14,
            )
    right.set_xticks(positions, [pool.replace("_", "\n") for pool in pools])
    right.set_ylabel("names the pool can claim")
    right.set_xlim(-0.6, len(pools) - 0.4)
    step = 100 if top > 200 else max(1, round(top / 5))
    ceiling = (int(top * 1.05) // step + 1) * step
    right.set_yticks(range(0, ceiling + 1, step))
    right.set_ylim(0, ceiling)
    right.spines[["top", "right"]].set_visible(False)
    right.legend(loc="upper right", frameon=False, bbox_to_anchor=(1.0, 1.08))

    save_figure(figure, out_path)
    print(
        json.dumps(
            {
                "endings": dict(endings),
                "kept_closed": kept,
                "before": before,
                "after": after,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
