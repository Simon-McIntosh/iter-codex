"""Draw break rates by physics domain and breaks by rule for the catalog reading."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt

from iter_codex.plotting.style import REFERENCE, SUBJECT, save_figure, use_style

HERE = Path(__file__).resolve().parent
RECORD = HERE / "decision-reading-lifts-sn-quality-s2.json"
OUT = (
    HERE.parents[2]
    / "figures"
    / "decision-reading-lifts-sn-quality"
    / "decision-reading-lifts-sn-quality-s2"
    / "break-rates-by-domain-and-rule.svg"
)
UNATTRIBUTED = "#b8327e"
CANVAS = (14, 11)


def main() -> None:
    record = json.loads(RECORD.read_text(encoding="utf-8"))
    domains = [
        (name, counts)
        for name, counts in record["counts_by_domain"].items()
        if counts["live"]
    ]
    domains.sort(
        key=lambda item: (item[1]["breaking"] / item[1]["live"], item[1]["live"])
    )
    rules = record["counts_by_rule"]

    use_style(
        **{
            "font.size": 11,
            "axes.labelsize": 13,
            "xtick.labelsize": 11,
            "ytick.labelsize": 10,
        }
    )
    figure, (left, right) = plt.subplots(
        1, 2, figsize=CANVAS, gridspec_kw={"width_ratios": [1.9, 1], "wspace": 0.34}
    )

    names = [name for name, _ in domains]
    rates = [100.0 * counts["breaking"] / counts["live"] for _, counts in domains]
    y = list(range(len(names)))
    left.barh(y, rates, color=SUBJECT, height=0.72, zorder=2)
    for index, (rate, (_, counts)) in enumerate(zip(rates, domains, strict=True)):
        left.text(
            rate + 0.6,
            index,
            f"{rate:.0f}%  ({counts['breaking']}/{counts['live']})",
            va="center",
            fontsize=10,
            zorder=3,
        )
    left.set_yticks(y)
    left.set_yticklabels(names)
    left.set_xlabel("names read as breaking a rule [% of live names]")
    left.set_xlim(0, min(100.0, max(rates) * 1.55 + 2.0))
    left.spines["top"].set_visible(False)
    left.spines["right"].set_visible(False)
    left.invert_yaxis()

    rule_keys = [key for key in rules if key != "unattributed"] + ["unattributed"]
    counts = [rules[key] for key in rule_keys]
    rule_y = list(range(len(rule_keys)))
    colours = [
        UNATTRIBUTED if key == "unattributed" else REFERENCE for key in rule_keys
    ]
    right.barh(rule_y, counts, color=colours, height=0.7, zorder=2)
    for index, value in enumerate(counts):
        right.text(value + 0.4, index, str(value), va="center", fontsize=10, zorder=3)
    right.set_yticks(rule_y)
    right.set_yticklabels(rule_keys)
    right.set_xlabel("names read as breaking the rule")
    right.set_xlim(0, max(counts) * 1.25 + 1)
    right.spines["top"].set_visible(False)
    right.spines["right"].set_visible(False)
    right.invert_yaxis()

    figure.subplots_adjust(left=0.27, right=0.97, top=0.98, bottom=0.055)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    receipt = save_figure(figure, OUT, clear_of=())
    print(receipt)


if __name__ == "__main__":
    main()
