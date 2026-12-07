"""Draw the inputs behind the names an earlier draw composed, and the outcome.

Left: two measures of how the inputs undermine consistency, each with its
Wilson 95% interval — the share of quantities on more than one path that were
composed to more than one spelling, and the share of paths whose quantity was
composed alone, against the plan's 5% bound. Right: the rules a per-rule reader
attributed to the composed names, per candidate form, for the two rules that
carry almost every flagged name.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

from iter_codex.plotting.style import CANVAS, REFERENCE, save_figure, use_style
from iter_codex.standard_names.benchmark import wilson_interval

HERE = Path(__file__).resolve().parent
REPO_ROOT = Path(__file__).resolve().parents[4]
RECORD = HERE / "compose-inputs-of-broken-names.json"
OUT_DIR = (
    REPO_ROOT
    / "docs/figures/decision-reading-lifts-sn-quality"
    / "decision-reading-lifts-sn-quality-s22"
)
OUT = OUT_DIR / "compose-inputs.svg"

SELECT = "#2878a5"
CURRENT = "#2e8b57"
BOUND = 0.05


def _pct(value: float) -> float:
    return value * 100.0


def draw(record: dict) -> None:
    use_style()
    figure, (left, right) = plt.subplots(1, 2, figsize=CANVAS, width_ratios=(1, 1))
    figure.set_size_inches(*CANVAS)

    form = record["diagnosis"]["select"]
    rows = [
        (
            "quantities with more than\none path, split across spellings",
            form["multi_spelling_quantities"],
            form["multi_path_quantities"],
        ),
        (
            "paths whose quantity was\ncomposed on its own",
            form["singleton_paths"],
            form["paths"],
        ),
    ]
    ys = list(range(len(rows)))[::-1]
    for y, (_label, hits, total) in zip(ys, rows, strict=True):
        share = hits / total
        low, high = wilson_interval(hits, total)
        left.barh(y, _pct(share), height=0.42, color=SELECT, zorder=3)
        left.plot([_pct(low), _pct(high)], [y, y], color="#1d1d1d", lw=1.2, zorder=4)
        left.plot(
            [_pct(low)] * 2, [y - 0.12, y + 0.12], color="#1d1d1d", lw=1.2, zorder=4
        )
        left.plot(
            [_pct(high)] * 2, [y - 0.12, y + 0.12], color="#1d1d1d", lw=1.2, zorder=4
        )
        left.text(
            _pct(high) + 2.5,
            y,
            f"{hits}/{total}",
            va="center",
            ha="left",
            fontsize=14,
            color="#1d1d1d",
        )
    left.set_ylim(-0.55, 1.62)
    left.axvline(_pct(BOUND), color=REFERENCE, lw=1.2, ls=":", zorder=2)
    left.text(_pct(BOUND) + 1.2, 1.44, "5% bound", color="#6a6a6a", fontsize=13)

    left.set_yticks(ys, [row[0] for row in rows], fontsize=14)
    left.set_xlim(0, 108)
    left.set_xticks([0, 20, 40, 60, 80, 100])
    left.set_xlabel("share of paths or quantities [%]", fontsize=16)
    left.set_title("Composition input on the earlier draw", fontsize=16, loc="left")
    left.spines[["top", "right"]].set_visible(False)

    rules = ("NR-5", "NR-1")
    counts = {
        name: [record["diagnosis"][name]["rule_counts"].get(rule, 0) for rule in rules]
        for name in ("select", "current")
    }
    xs = [0, 1]
    width = 0.34
    for offset, (name, colour) in zip(
        (-width / 2, width / 2),
        (("select", SELECT), ("current", CURRENT)),
        strict=True,
    ):
        right.bar(
            [x + offset for x in xs],
            counts[name],
            width=width,
            color=colour,
            zorder=3,
            label=name,
        )
        for x, value in zip(xs, counts[name], strict=True):
            right.text(
                x + offset,
                value + 2.5,
                str(value),
                ha="center",
                fontsize=13,
                color="#1d1d1d",
            )
    right.set_xticks(xs, [f"rule {rule}" for rule in rules], fontsize=14)
    right.set_ylabel("paths a rule flags", fontsize=16)
    right.set_title("What the per-rule reader faults", fontsize=16, loc="left")
    right.set_ylim(0, max(max(v) for v in counts.values()) * 1.25)
    right.set_yticks([0, 5, 10, 15, 20, 25, 30])
    right.spines[["top", "right"]].set_visible(False)
    right.legend(frameon=False, fontsize=13, loc="upper right")

    figure.tight_layout()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    receipt = save_figure(figure, OUT)
    print(json.dumps(receipt, indent=1, default=str))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    draw(json.loads(RECORD.read_text()))


if __name__ == "__main__":
    main()
