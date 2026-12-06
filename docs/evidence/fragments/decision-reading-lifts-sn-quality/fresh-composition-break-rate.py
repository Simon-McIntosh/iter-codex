"""Draw how often freshly composed names break a rule, against the earlier draw.

Left: the share of read names that break a rule on each arm, with its 95%
Wilson interval — the default pipeline, the arm with the naming rules withheld,
and the arm with the settled rulings and the domain grouping withheld — beside
the 20% bound, the 46.9% of the earlier candidate-selection draw and the 28.3%
the same reader flags on the accepted catalog. Right: each withheld arm's paired
difference against the default, over the paths both composed, with its 95%
interval and the zero line.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

from iter_codex.plotting.style import CANVAS, REFERENCE, save_figure, use_style

HERE = Path(__file__).resolve().parent
REPO_ROOT = Path(__file__).resolve().parents[4]
RECORD = HERE / "fresh-composition-follows-the-rules.json"
OUT_DIR = (
    REPO_ROOT
    / "docs/figures/decision-reading-lifts-sn-quality"
    / "decision-reading-lifts-sn-quality-s22"
)
OUT = OUT_DIR / "break-rate.svg"

DEFAULT = "#2e8b57"
ABLATE = "#7fb79b"
CONTROL = REFERENCE
EARLIER = 0.469
BOUND = 0.20
INK = "#1d1d1d"
GREY_TEXT = "#6a6a6a"


def _pct(value: float) -> float:
    return value * 100.0


def draw(record: dict) -> None:
    use_style()
    figure, (left, right) = plt.subplots(1, 2, figsize=CANVAS, width_ratios=(1.25, 1))
    figure.set_size_inches(*CANVAS)

    arms = [
        ("rules withheld", record["per_arm"]["control"]["decisions"], CONTROL),
    ]
    if record.get("ablation"):
        arms.append(
            (
                "rulings and grouping withheld",
                record["per_arm"]["ablate"]["decisions"],
                ABLATE,
            )
        )
    arms.append(
        ("default pipeline", record["per_arm"]["default"]["decisions"], DEFAULT)
    )
    ys = list(range(len(arms)))[::-1]
    for y, (_, reading, colour) in zip(ys, arms, strict=True):
        share = reading["rate"]
        low, high = reading["wilson"]
        left.barh(y, _pct(share), height=0.42, color=colour, zorder=3)
        left.plot([_pct(low), _pct(high)], [y, y], color=INK, lw=1.2, zorder=4)
        left.plot([_pct(low)] * 2, [y - 0.12, y + 0.12], color=INK, lw=1.2, zorder=4)
        left.plot([_pct(high)] * 2, [y - 0.12, y + 0.12], color=INK, lw=1.2, zorder=4)
        left.text(
            54.5,
            y,
            f"{reading['breaks']}/{reading['n']}",
            va="center",
            ha="left",
            fontsize=14,
            color=INK,
        )
    top = len(arms) - 1 + 0.9
    left.set_ylim(-0.6, top)
    bound_line = left.axvline(_pct(BOUND), color=REFERENCE, lw=1.2, ls=":", zorder=2)
    left.text(_pct(BOUND) + 1.2, top - 0.28, "20% bound", color=GREY_TEXT, fontsize=13)
    earlier_line = left.axvline(_pct(EARLIER), color=INK, lw=1.2, ls="--", zorder=2)
    left.text(
        _pct(EARLIER) + 1.5,
        top - 0.28,
        "earlier draw 46.9%",
        color=GREY_TEXT,
        fontsize=13,
        ha="left",
    )
    catalog = record.get("catalog_base_rate") or {}
    catalog_line = None
    if catalog.get("share") is not None:
        catalog_line = left.axvline(
            _pct(catalog["share"]), color=REFERENCE, lw=1.2, ls="-.", zorder=2
        )
        left.text(
            _pct(catalog["share"]) + 1.2,
            top - 0.48,
            f"catalog {_pct(catalog['share']):.1f}%",
            color=GREY_TEXT,
            fontsize=13,
        )
    left.set_yticks(ys, [arm[0] for arm in arms], fontsize=14)
    left.set_xlim(0, 68)
    left.set_xticks([0, 10, 20, 30, 40, 50, 60])
    left.set_xlabel("names that break a rule [%]", fontsize=16)
    left.set_title("Break rate on the fresh draw", fontsize=16, loc="left")
    left.spines[["top", "right"]].set_visible(False)

    comparisons = [("rules withheld", record["paired_difference"], CONTROL)]
    if record.get("ablation"):
        comparisons.append(
            ("rulings and grouping withheld", record["ablation"], ABLATE)
        )
    offsets = (
        [0.0]
        if len(comparisons) == 1
        else [0.36 * row for row in list(range(len(comparisons)))[::-1]]
    )
    bounds: list[float] = []
    for y, (_, comparison, colour) in zip(offsets, comparisons, strict=True):
        low, high = comparison["interval"]
        bounds.extend([_pct(low), _pct(high)])
        right.plot(
            [_pct(low), _pct(high)],
            [y, y],
            color=INK,
            lw=2.4,
            solid_capstyle="butt",
            zorder=3,
        )
        right.plot([_pct(low)] * 2, [y - 0.12, y + 0.12], color=INK, lw=1.2, zorder=4)
        right.plot([_pct(high)] * 2, [y - 0.12, y + 0.12], color=INK, lw=1.2, zorder=4)
        right.plot(
            [_pct(comparison["difference"])],
            [y],
            marker="o",
            color=colour,
            markersize=9,
            zorder=5,
        )
    zero_line = right.axvline(0.0, color=REFERENCE, lw=1.2, ls=":", zorder=2)
    lo = min(min(bounds), -1.0)
    hi = max(max(bounds), 1.0)
    right.set_xlim(lo * 1.3, hi * 1.3)
    step = 5 if hi - lo <= 60 else 10
    right.set_xticks(
        [
            tick
            for tick in range(int(lo), int(hi) + step, step)
            if lo * 1.3 < tick < hi * 1.3
        ]
    )
    right.set_ylim(-0.6, offsets[0] + 0.7)
    right.set_yticks(offsets, [name for name, _, _ in comparisons], fontsize=13)
    right.set_xlabel("break-rate difference [points]", fontsize=16)
    right.set_title("Withheld minus default, paired", fontsize=16, loc="left")
    right.spines[["top", "right", "left"]].set_visible(False)

    figure.tight_layout()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    decoration = [bound_line, earlier_line, zero_line]
    if catalog_line is not None:
        decoration.append(catalog_line)
    receipt = save_figure(figure, OUT, decoration=decoration)
    print(json.dumps(receipt, indent=1, default=str))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    draw(json.loads(RECORD.read_text()))


if __name__ == "__main__":
    main()
