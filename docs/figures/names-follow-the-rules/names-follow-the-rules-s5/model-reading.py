"""Draw the model reader's score against each held-out set.

Reads the committed report so the figure cannot drift from it.

    uv run python docs/figures/names-follow-the-rules/names-follow-the-rules-s5/
        model-reading.py --report <catalog-model-reading.json> --out <figure.svg>

Every row is a share correct, so one axis reads them together: agreement with
the blind hand read, the real defects flagged, the not-defects left unflagged,
and the ruled names given their recorded verdict. Each interval is Wilson's
95% share interval on that set's own size. The hand row is drawn only when the
report carries a sample agreement; a report with no comparison has no such row.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt  # noqa: E402

from iter_codex.plotting.style import (  # noqa: E402
    CANVAS,
    REFERENCE,
    SUBJECT,
    save_figure,
    use_style,
)


def wilson(correct: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson's 95% interval for a share of ``total`` trials."""
    if total <= 0:
        return 0.0, 1.0
    p = correct / total
    denom = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def scores(report: dict) -> list[tuple[str, int, int]]:
    """Each held-out set as a share correct, with its own size."""
    sample = report.get("hand_sample") or {}
    controls = report.get("controls") or []
    not_defects = [item for item in controls if item["expected"] == "conforms"]
    defects = [item for item in controls if item["expected"] == "breaks_a_rule"]
    ruled = report.get("ruled_verdicts") or []
    rows: list[tuple[str, int, int]] = []
    if sample.get("total"):
        rows.append(
            (
                "hand-sample agreement",
                int(sample.get("agreement") or 0),
                int(sample["total"]),
            )
        )
    rows.extend(
        [
            (
                "real defects flagged",
                sum(1 for item in defects if item["met"]),
                len(defects),
            ),
            (
                "not-defects unflagged",
                sum(1 for item in not_defects if item["reader"] == "conforms"),
                len(not_defects),
            ),
            (
                "ruled verdicts met",
                sum(1 for item in ruled if item["met"]),
                len(ruled),
            ),
        ]
    )
    return rows


def draw(report: dict):
    use_style()
    figure, axis = plt.subplots(figsize=CANVAS)
    figure.subplots_adjust(left=0.23, right=0.95)

    rows = scores(report)
    labels = [label for label, _, _ in rows]
    ys = list(range(len(rows)))[::-1]
    for row_y, (label, correct, total) in zip(ys, rows, strict=True):
        share = correct / total if total else 0.0
        low, high = wilson(correct, total)
        axis.plot([low, high], [row_y, row_y], color=REFERENCE, linewidth=1.2)
        axis.plot([share], [row_y], "o", color=SUBJECT, markersize=8, zorder=3)
        note = (
            f"{total - correct} of {total} flagged"
            if label.startswith("not-defects")
            else f"{correct}/{total}"
        )
        axis.annotate(
            note,
            (max(high, share), row_y),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
        )

    axis.set_yticks(ys, labels)
    axis.set_ylim(-0.6, len(rows) - 0.4)
    axis.set_xlim(0, 1.18)
    axis.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    axis.set_xticklabels(["0", "25", "50", "75", "100%"])
    axis.set_xlabel("share correct")
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    return figure


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    report = json.loads(args.report.read_text(encoding="utf-8"))
    figure = draw(report)
    print(save_figure(figure, args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
