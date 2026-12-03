"""Draw the two family readers' detection-curve areas side by side."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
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

VERDICTS = ("quantity", "spelling", "template", "combined")
RECORD = (
    ROOT / "docs/evidence/fragments/decision-reading-lifts-sn-quality/"
    "family-verdicts-reading.json"
)


def read_rows(record: dict) -> list[dict]:
    """Each verdict's two reader areas with intervals, and its paired difference."""
    rows = []
    for verdict in VERDICTS:
        answered = record["answers"][verdict]
        arms = {}
        for arm in ("current-stage", "decision-reader"):
            measured = answered["arms"][arm]
            arms[arm] = {
                "area": measured["area"]["value"],
                "interval": measured["area"]["bootstrap_95"],
                "refusals": measured["refusals"]["count"],
            }
        pair = answered["paired_differences"][0]
        rows.append(
            {
                "verdict": verdict,
                "arms": arms,
                "difference": pair["difference"],
                "interval": pair["interval"],
            }
        )
        print(
            f"{verdict}: "
            + ", ".join(
                f"{arm} {data['area']:.3f} {data['interval']}"
                for arm, data in arms.items()
            )
            + f", paired {pair['difference']:+.3f} {pair['interval']}"
        )
    return rows


def draw(rows: list[dict]):
    use_style()
    figure, (areas, pairs) = plt.subplots(
        1, 2, figsize=CANVAS, gridspec_kw={"width_ratios": [2.0, 1.0]}
    )
    figure.subplots_adjust(left=0.14, right=0.90, top=0.82, bottom=0.18, wspace=0.34)

    centres = {row["verdict"]: len(rows) - 1 - index for index, row in enumerate(rows)}
    readers = (
        ("current-stage", "current stage", REFERENCE, "--", -0.28),
        ("decision-reader", "decision reader", SUBJECT, "-", 0.28),
    )
    for row in rows:
        centre = centres[row["verdict"]]
        for arm, label, colour, linestyle, offset in readers:
            low, high = row["arms"][arm]["interval"]
            areas.plot(
                [low, high],
                [centre + offset, centre + offset],
                color=colour,
                linestyle=linestyle,
                linewidth=2.6,
                solid_capstyle="butt",
                label=label if row["verdict"] == "quantity" else None,
            )
            areas.plot(
                [row["arms"][arm]["area"]],
                [centre + offset],
                marker="o",
                markersize=6,
                color=colour,
                linestyle="none",
            )

    areas.set_yticks(
        [centres[verdict] for verdict in VERDICTS],
        list(VERDICTS),
    )
    areas.set_xlabel("detection-curve area [1]")
    areas.set_xlim(-0.02, 1.05)
    areas.set_xticks([tick / 10 for tick in range(0, 11, 2)])
    areas.set_ylim(-0.55, len(rows) - 0.45)

    for row in rows:
        centre = centres[row["verdict"]]
        low, high = row["interval"]
        pairs.plot(
            [low, high],
            [centre, centre],
            color=SUBJECT,
            linewidth=2.6,
            solid_capstyle="butt",
        )
        pairs.plot(
            [row["difference"]],
            [centre],
            marker="o",
            markersize=6,
            color=SUBJECT,
            linestyle="none",
        )
        pairs.annotate(
            f"{row['difference']:+.2f}",
            (high + 0.04, centre),
            fontsize=14,
            color=SUBJECT,
            ha="left",
            va="center",
        )
    pairs.axvline(0.0, color=REFERENCE, linestyle=":", linewidth=1.2)
    pairs.set_yticks([])
    pairs.set_ylim(-0.55, len(rows) - 0.45)
    # The label sits just beyond each interval's high end, so the axis must
    # leave room for the widest label or matplotlib drops it as clipped.
    upper = max(0.85, max(row["interval"][1] for row in rows) + 0.25)
    pairs.set_xlim(-0.20, upper)
    pairs.set_xticks([tick / 4 for tick in range(0, int(upper * 4) + 1)])
    pairs.set_xlabel("paired difference [1]")

    for axis in (areas, pairs):
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    handles, labels = areas.get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=2,
        frameon=False,
    )
    return figure


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    arguments = parser.parse_args()
    record = json.loads(RECORD.read_text())
    rows = read_rows(record)
    figure = draw(rows)
    receipt = save_figure(figure, arguments.out)
    print(json.dumps({"receipt": receipt}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
