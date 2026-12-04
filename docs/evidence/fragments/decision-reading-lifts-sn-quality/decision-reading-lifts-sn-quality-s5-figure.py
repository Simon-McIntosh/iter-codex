"""Plot the catalog quality ledger: defective share against reading date."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt

from iter_codex.plotting.style import REFERENCE, SUBJECT, save_figure, use_style

HERE = Path(__file__).resolve().parent
LEDGER = HERE / "decision-reading-lifts-sn-quality-s5-ledger.json"
OUT = (
    HERE.parents[2]
    / "figures"
    / "decision-reading-lifts-sn-quality"
    / "decision-reading-lifts-sn-quality-s5"
    / "defective-share-by-reading-date.svg"
)
DESCRIPTIONS = REFERENCE


def rate(row: dict) -> float:
    total = (
        row["breaks_total"]
        if row["kind"] == "names"
        else row["descriptions_defective_total"]
    )
    return 100.0 * total / row["live_names_read"]


def main() -> None:
    ledger = json.loads(LEDGER.read_text(encoding="utf-8"))
    names = [row for row in ledger["rows"] if row["kind"] == "names"]
    descriptions = [row for row in ledger["rows"] if row["kind"] == "descriptions"]

    use_style()
    figure, axis = plt.subplots(figsize=(14, 7.2))

    name_dates = [date.fromisoformat(row["date"]) for row in names]
    name_rates = [rate(row) for row in names]
    axis.plot(
        name_dates,
        name_rates,
        color=SUBJECT,
        linewidth=3.0,
        marker="o",
        markersize=7,
        zorder=3,
        label="names, read as breaking a rule",
    )
    axis.annotate(
        f"rules {names[0]['rules_version']}",
        (name_dates[0], name_rates[0]),
        textcoords="offset points",
        xytext=(0, -18),
        ha="center",
        fontsize=12,
        color=SUBJECT,
        zorder=4,
    )
    axis.annotate(
        f"rules {names[-1]['rules_version']}",
        (name_dates[-1], name_rates[-1]),
        textcoords="offset points",
        xytext=(0, 11),
        ha="center",
        fontsize=12,
        color=SUBJECT,
        zorder=4,
    )

    description_dates = [date.fromisoformat(row["date"]) for row in descriptions]
    description_rates = [rate(row) for row in descriptions]
    axis.plot(
        description_dates,
        description_rates,
        linestyle="none",
        marker="s",
        markersize=9,
        color=DESCRIPTIONS,
        zorder=3,
        label="descriptions, read as defective",
    )
    for row, day, value in zip(
        descriptions, description_dates, description_rates, strict=True
    ):
        axis.annotate(
            f"descriptions, rules {row['rules_version']}",
            (day, value),
            textcoords="offset points",
            xytext=(-10, 10),
            ha="right",
            fontsize=12,
            color=DESCRIPTIONS,
            zorder=4,
        )

    axis.set_xlabel("reading date")
    axis.set_ylabel("read as defective [% of live items read]")
    axis.set_ylim(0, 32)
    axis.set_yticks([0, 5, 10, 15, 20, 25, 30])
    axis.set_xlim(
        mdates.date2num(name_dates[0]) - 0.5,
        mdates.date2num(name_dates[-1]) + 0.9,
    )
    axis.set_xticks(
        sorted({*name_dates, *description_dates}),
        [day.strftime("%m-%d") for day in sorted({*name_dates, *description_dates})],
    )
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.legend(frameon=False, loc="upper left", fontsize=13)

    figure.subplots_adjust(left=0.06, right=0.98, top=0.95, bottom=0.1)
    receipt = save_figure(figure, OUT, clear_of=())
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
