"""Draw the break rate of the freshly composed names, per arm and reader.

Each bar is the share of names a reader faults, with its Wilson 95% interval
per arm. Three readers appear: the decision model, the chat reader, and the
label the two produce together after adjudication — the reading the plan's
gate is stated on. The dotted line is the gate: the interval's upper end must
sit at or below 0.20. The dashed line is what the candidate-selection form of
the same draw scored, so the figure reads against the number it improves on.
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

DEFAULT = "#2878a5"
CONTROL = "#929292"
BOUND = 0.20
REFERENCE_RATE = 0.469
READERS = ("chat", "decisions", "adjudicated")


def _pct(value: float) -> float:
    return value * 100.0


def draw(record: dict) -> None:
    use_style()
    figure, axis = plt.subplots(figsize=CANVAS)
    figure.set_size_inches(*CANVAS)

    width = 0.34
    xs = list(range(len(READERS)))
    for offset, (arm, colour, label) in zip(
        (-width / 2, width / 2),
        (("default", DEFAULT, "default"), ("control", CONTROL, "rules withheld")),
        strict=True,
    ):
        rows = [record["per_arm"].get(arm, {}).get(reader, {}) for reader in READERS]
        rates = [_pct(row.get("rate") or 0.0) for row in rows]
        low = [_pct((row.get("wilson") or [0.0, 0.0])[0]) for row in rows]
        high = [_pct((row.get("wilson") or [0.0, 0.0])[1]) for row in rows]
        positions = [x + offset for x in xs]
        axis.bar(positions, rates, width=width, color=colour, zorder=3, label=label)
        axis.errorbar(
            positions,
            rates,
            yerr=[
                [rate - low_value for rate, low_value in zip(rates, low, strict=True)],
                [
                    high_value - rate
                    for rate, high_value in zip(rates, high, strict=True)
                ],
            ],
            fmt="none",
            ecolor="#1d1d1d",
            elinewidth=1.2,
            capsize=4,
            zorder=4,
        )
        for position, row in zip(positions, rows, strict=True):
            count = row.get("breaks")
            total = row.get("n")
            if count is None or total is None:
                continue
            axis.text(
                position,
                _pct(row["wilson"][1]) + 1.5,
                f"{count}/{total}",
                ha="center",
                va="bottom",
                fontsize=13,
                color="#1d1d1d",
            )

    axis.axhline(_pct(BOUND), color=REFERENCE, lw=1.2, ls=":", zorder=2)
    axis.axhline(_pct(REFERENCE_RATE), color="#6a6a6a", lw=1.2, ls="--", zorder=2)
    axis.text(
        len(xs) - 0.55,
        _pct(REFERENCE_RATE) + 1.0,
        "candidate selection",
        color="#6a6a6a",
        fontsize=13,
        ha="right",
    )
    axis.text(
        len(xs) - 0.55,
        _pct(BOUND) + 1.0,
        "gate upper bound",
        color="#6a6a6a",
        fontsize=13,
        ha="right",
    )
    axis.set_xticks(xs, ["chat reader", "decision model", "adjudicated"], fontsize=14)
    axis.set_ylabel("names that break a rule [%]", fontsize=16)
    axis.set_ylim(0, 100)
    axis.set_yticks([0, 20, 40, 60, 80, 100])
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, fontsize=13, loc="upper right")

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
