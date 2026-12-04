"""Draw the break rate of each composition form beside the paired differences.

Left: the share of paths whose composed name breaks a rule, by form, with its
Wilson 95% interval. Right: the paired difference in that share between
selection and each of the two forms it is measured against, with its 95%
bootstrap interval and the zero line.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

from iter_codex.plotting.style import CANVAS, REFERENCE, SUBJECT, save_figure, use_style

HERE = Path(__file__).resolve().parent
NODE = "decision-reading-lifts-sn-quality-s17"
FRAGMENTS = (
    Path(__file__).resolve().parents[4]
    / "docs"
    / "evidence"
    / "fragments"
    / "decision-reading-lifts-sn-quality"
)
OUT = HERE / "break-rate-by-composition-form.svg"

FORMS = ("current", "select", "seeded", "control")
FORM_NAMES = {
    "current": "current single\ncomposition",
    "select": "keep the lowest\nreader probability",
    "seeded": "seeded pick from\nthe same candidates",
    "control": "keep the highest\nreader probability",
}
COMPARISONS = (
    ("select_minus_current", "selection minus\ncurrent form"),
    ("select_minus_seeded", "selection minus\nseeded pick"),
)


def load_record(path: Path) -> dict:
    """The form measure, from a descriptive record or from the node record's block."""
    payload = json.loads(path.read_text())
    if "forms" not in payload and isinstance(payload.get("descriptive"), dict):
        payload = payload["descriptive"]
    if "forms" not in payload:
        raise SystemExit(f"{path} carries no per-form measurement")
    return payload


def draw_rates(axis, record: dict) -> None:
    rows = list(reversed(FORMS))
    for row, form in enumerate(rows):
        data = record["forms"][form]
        rate = data["break_rate"]
        low, high = data["wilson"]
        colour = SUBJECT if form == "select" else REFERENCE
        axis.plot(
            [rate], [row], "o", color=colour, markersize=11, markeredgewidth=0, zorder=3
        )
        axis.plot(
            [low, high],
            [row, row],
            "-",
            color=colour,
            linewidth=2.6,
            solid_capstyle="butt",
            zorder=2,
        )
        for edge in (low, high):
            axis.plot(
                [edge, edge],
                [row - 0.12, row + 0.12],
                "-",
                color=colour,
                linewidth=1.2,
                zorder=2,
            )
    axis.set_yticks(range(len(rows)))
    axis.set_yticklabels([FORM_NAMES[form] for form in rows])
    axis.set_ylim(-0.7, len(rows) - 0.3)
    axis.set_xlabel("break rate [%]")
    axis.set_xlim(0, 1)
    axis.xaxis.set_major_formatter(lambda value, _pos: f"{value * 100:.0f}")
    axis.spines["left"].set_visible(False)
    axis.tick_params(axis="y", length=0)


def draw_differences(axis, record: dict) -> None:
    rows = COMPARISONS
    for row, (key, _name) in enumerate(reversed(rows)):
        data = record.get("comparisons", {}).get(key)
        if data is None:
            continue
        difference = data["difference"]
        low, high = data["interval"]
        axis.plot(
            [low, high],
            [row, row],
            "-",
            color=SUBJECT,
            linewidth=2.6,
            solid_capstyle="butt",
            zorder=2,
        )
        for edge in (low, high):
            axis.plot(
                [edge, edge],
                [row - 0.12, row + 0.12],
                "-",
                color=SUBJECT,
                linewidth=1.2,
                zorder=2,
            )
        axis.plot(
            [difference],
            [row],
            "o",
            color=SUBJECT,
            markersize=11,
            markeredgewidth=0,
            zorder=3,
        )
    axis.axvline(0.0, color=REFERENCE, linewidth=1.2, linestyle=":", zorder=1)
    axis.set_yticks(range(len(rows)))
    axis.set_yticklabels([name for _key, name in reversed(rows)])
    axis.set_ylim(-0.7, len(rows) - 0.3)
    axis.set_xlim(-0.18, 0.08)
    axis.set_xlabel("break-rate difference [% points]")
    axis.xaxis.set_major_formatter(
        lambda value, _pos: "0" if value == 0 else f"{value * 100:+.0f}"
    )
    axis.tick_params(axis="y", length=0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", type=Path, default=None)
    args = parser.parse_args()
    record_path = args.record
    if record_path is None:
        measured = FRAGMENTS / f"{NODE}.json"
        described = FRAGMENTS / f"{NODE}-descriptive.json"
        record_path = measured if measured.is_file() else described
    record = load_record(record_path)

    use_style()
    figure, (left, right) = plt.subplots(
        1,
        2,
        figsize=CANVAS,
        gridspec_kw={"width_ratios": [1.25, 1.0], "wspace": 0.42},
    )
    figure.subplots_adjust(left=0.21, right=0.96, bottom=0.15, top=0.93)
    draw_rates(left, record)
    draw_differences(right, record)
    print(json.dumps(save_figure(figure, OUT)))


if __name__ == "__main__":
    main()
