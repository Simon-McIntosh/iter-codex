"""Draw the pilot: what the cohort ended as, what it cost, and who checked it.

Four panels. Top left, the end state of every cohort source, with the accepted
share in the feature colour and every other outcome in the population grey.
Top right, the projected spend of the wider run by needing-work class against
the pilot's own measure. Bottom left, the two blind readers: the defect share
they found in the sample, the share of known-defective plants each caught, and
the share of known-sound plants each flagged, each with its 95% interval and
against the bar the release rule sets. Bottom right, wall clock per source
advanced for each arm of the run, which is what the duration interval spans.

Writes one SVG and one PNG, and refuses to write either while a label runs off
the canvas or two labels overlap.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
FRAGMENTS = Path(__file__).resolve().parent
FIGURES = ROOT / "figures" / "sn-full-dd-continuation" / "sn-full-dd-continuation-s10"

OUTCOMES = FRAGMENTS / "pilot-outcomes.json"
PROJECTION = FRAGMENTS / "pilot-projection.json"
SCORE = FRAGMENTS / "pilot-score.json"
ARMS = FRAGMENTS / "pilot-arms.json"

ACCEPTED = "#2a6fb0"
POPULATION = "#929292"
NEUTRAL = "#4a4a4a"
LIMIT = "#b03030"
BAR = "#b03030"

SHORT = {
    "accepted_name_and_documentation": "accepted name and documentation",
    "documentation_attempts_exhausted": "documentation exhausted",
    "documentation_reviewed_below_floor": "documentation below floor",
    "documentation_never_claimed": "documentation never claimed",
    "documentation_held_by_open_edit": "documentation held by open edit",
    "documentation_awaiting_review": "documentation awaiting review",
    "documentation_not_accepted": "documentation not accepted",
    "name_attempts_exhausted": "name exhausted",
    "name_withheld_by_unresolved_review": "name withheld, review unresolved",
    "name_quarantined_by_validation": "name quarantined by validation",
    "name_reviewed_below_floor": "name below floor",
    "name_held_by_open_edit": "name held by open edit",
    "vocabulary_gap": "vocabulary gap",
    "failed_with_reason": "failed with a recorded reason",
    "no_name": "no name",
    "superseded_name": "superseded",
    "neither": "no outcome recorded",
}

CLASS_SHORT = {
    "accepted_name_documentation_not_accepted": "documentation not accepted",
    "name_below_acceptance_floor": "name below floor",
    "extracted_awaiting_compose": "awaiting composition",
    "vocabulary_gap": "vocabulary gap",
    "name_awaiting_review": "awaiting review",
    "superseded_name": "superseded",
    "accepted_name_documentation_exhausted": "documentation exhausted",
    "name_at_attempt_cap": "name at attempt cap",
    "writer_refused": "writer refused",
    "orphaned_source_binding": "orphaned binding",
}


def load() -> dict[str, Any]:
    return {
        "outcomes": json.loads(OUTCOMES.read_text()),
        "projection": json.loads(PROJECTION.read_text()),
        "score": json.loads(SCORE.read_text()),
        "arms": json.loads(ARMS.read_text()),
    }


def figure_checks(fig: Any, labels: list) -> dict:
    """Refuse a figure whose text runs off the canvas or overlaps."""
    from matplotlib.text import Text

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    width, height = fig.canvas.get_width_height()
    boxes = {}
    outside = []
    for artist in fig.findobj(Text):
        if not artist.get_visible() or not artist.get_text().strip():
            continue
        box = artist.get_window_extent(renderer)
        boxes[id(artist)] = box
        if (
            box.x0 < -0.5
            or box.y0 < -0.5
            or box.x1 > width + 0.5
            or box.y1 > height + 0.5
        ):
            outside.append(artist.get_text())
    axis_labels = [
        artist for axis in fig.axes for artist in (axis.xaxis.label, axis.yaxis.label)
    ]
    collisions = []
    for index, artist in enumerate(labels):
        box = boxes[id(artist)]
        for other in labels[index + 1 :] + axis_labels:
            if other is None or id(other) not in boxes:
                continue
            if box.overlaps(boxes[id(other)]):
                collisions.append((artist.get_text(), other.get_text()))
    if outside or collisions:
        raise RuntimeError(
            "figure rejected: text outside the canvas "
            f"{outside}; overlapping labels {collisions}"
        )
    return {
        "texts_checked": len(boxes),
        "outside_canvas": 0,
        "overlapping_labels": 0,
        "canvas_px": f"{width}x{height}",
    }


def declare_canvas_cm(svg: Path, inches: Any) -> None:
    """Declare the canvas in centimetres so it drops onto a slide at that size."""
    import re

    width_cm, height_cm = (round(float(side) * 2.54, 2) for side in inches)
    text = svg.read_text()
    text = re.sub(
        r'(<svg[^>]*?)width="[^"]*" height="[^"]*"',
        rf'\1width="{width_cm}cm" height="{height_cm}cm"',
        text,
        count=1,
    )
    svg.write_text(text)


def draw(data: dict[str, Any], svg: Path, png: Path | None) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    try:
        plt.style.use("data-ink")
    except OSError:
        plt.rcParams.update(
            {
                "axes.spines.top": False,
                "axes.spines.right": False,
                "axes.grid": False,
                "axes.labelsize": 16,
                "xtick.labelsize": 14,
                "ytick.labelsize": 14,
                "legend.fontsize": 14,
                "font.size": 14,
            }
        )

    outcomes = data["outcomes"]
    projection = data["projection"]
    score = data["score"]
    arms = data["arms"]["arms"]
    labels: list = []
    fig, axes = plt.subplots(2, 2, figsize=(14, 7.2))

    # (a) what every cohort source ended as.
    ax = axes[0][0]
    counts = sorted(outcomes["outcomes"].items(), key=lambda kv: kv[1])
    names = [SHORT.get(k, k) for k, _ in counts]
    values = [v for _, v in counts]
    colours = [
        ACCEPTED if k == "accepted_name_and_documentation" else POPULATION
        for k, _ in counts
    ]
    ax.barh(range(len(values)), values, color=colours, height=0.68, zorder=3)
    for index, value in enumerate(values):
        labels.append(
            ax.annotate(
                f"{value}",
                (value, index),
                xytext=(4, 0),
                textcoords="offset points",
                va="center",
                color=NEUTRAL,
                fontsize=14,
            )
        )
    ax.set_yticks(range(len(names)), names)
    ax.set_xlim(0, max(values) * 1.16)
    ax.set_xlabel("cohort sources")
    ax.set_title("a  end state of the 399 cohort sources", loc="left", fontsize=16)

    # (b) projected spend of the wider run, by needing-work class.
    ax = axes[0][1]
    rows = [
        (k, v)
        for k, v in projection["by_class"].items()
        if v.get("projected_cost_usd") is not None
    ]
    rows.sort(key=lambda kv: kv[1]["projected_cost_usd"])
    names = [CLASS_SHORT.get(k, k) for k, _ in rows]
    point = [v["projected_cost_usd"] for _, v in rows]
    low = [v["interval_usd"][0] for _, v in rows]
    high = [v["interval_usd"][1] for _, v in rows]
    ax.barh(range(len(rows)), point, color=POPULATION, height=0.68, zorder=3)
    for index in range(len(rows)):
        ax.plot([low[index], high[index]], [index, index], color=NEUTRAL, linewidth=1.2)
        labels.append(
            ax.annotate(
                f"{point[index]:.0f}",
                (point[index], index),
                xytext=(5, 0),
                textcoords="offset points",
                va="center",
                color=NEUTRAL,
                fontsize=14,
            )
        )
    ax.set_yticks(range(len(names)), names)
    ax.set_xlim(0, max(high) * 1.18)
    ax.set_xlabel("projected spend [USD]")
    total = projection["total"]
    ax.set_title(
        f"b  projected wider run: {total['projected_cost_usd']:.0f} USD "
        f"[{total['interval_usd'][0]:.0f}, {total['interval_usd'][1]:.0f}]",
        loc="left",
        fontsize=16,
    )

    # (c) the blind readers against the bar and against the plants.
    ax = axes[1][0]
    readers = list(score["readers"])
    series = [
        ("sample_defective", "defect share in the sample", ACCEPTED),
        ("planted_defect_recall", "known defects caught", NEUTRAL),
        ("planted_sound_false_alarm", "known sound flagged", POPULATION),
    ]
    offsets = [-0.22, 0.0, 0.22]
    for r_index, reader in enumerate(readers):
        for s_index, (key, _label, colour) in enumerate(series):
            block = score["readers"][reader][key]
            share = block["share"]
            if share is None:
                continue
            x = r_index + offsets[s_index]
            low, high = block["wilson95"]
            ax.plot([x, x], [low, high], color=colour, linewidth=1.4, zorder=2)
            ax.plot([x], [share], marker="o", color=colour, markersize=8, zorder=4)
            labels.append(
                ax.annotate(
                    f"{share:.2f}",
                    (x, share),
                    xytext=(0, 9),
                    textcoords="offset points",
                    ha="center",
                    color=colour,
                    fontsize=12,
                )
            )
    ax.axhline(score["bar"]["max_defect_rate"], color=BAR, linewidth=1.2, linestyle=":")
    ax.set_xticks(range(len(readers)), [r.split("/")[-1] for r in readers])
    ax.set_xlim(-0.6, len(readers) - 0.4)
    ax.set_ylim(-0.03, 1.12)
    ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_ylabel("share")
    ax.set_title(
        "c  blind reading: filled blue defect share, dotted red the release bar",
        loc="left",
        fontsize=16,
    )

    # (d) wall clock per source advanced, per arm, which the duration spans.
    ax = axes[1][1]
    ordered = sorted(arms, key=lambda a: a["started"])
    rates = [a["s_per_source"] for a in ordered]
    ax.plot(
        range(len(rates)),
        rates,
        color=ACCEPTED,
        linewidth=2.6,
        marker="o",
        markersize=7,
        zorder=4,
    )
    for index, rate in enumerate(rates):
        labels.append(
            ax.annotate(
                f"{rate:.0f}",
                (index, rate),
                xytext=(0, 10),
                textcoords="offset points",
                ha="center",
                color=ACCEPTED,
                fontsize=12,
            )
        )
    low_s, high_s = projection["seconds_per_source_measured"]
    ax.axhline(low_s, color=POPULATION, linewidth=1.2, linestyle=":")
    ax.axhline(high_s, color=POPULATION, linewidth=1.2, linestyle=":")
    ax.set_xticks(range(len(rates)), [f"arm {i + 1}" for i in range(len(rates))])
    ax.set_xlim(-0.5, len(rates) - 0.5)
    ax.set_ylim(0, high_s * 1.22)
    ax.set_ylabel("seconds per source advanced")
    ax.set_title(
        "d  each arm's rate; dotted grey the two ends of the duration interval",
        loc="left",
        fontsize=16,
    )

    fig.tight_layout(pad=1.4)
    checks = figure_checks(fig, labels)
    svg.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(svg)
    declare_canvas_cm(svg, fig.get_size_inches())
    if png is not None:
        fig.savefig(png, dpi=200)
    plt.close(fig)
    return checks


def main() -> None:
    data = load()
    svg = FIGURES / "pilot.svg"
    png = FIGURES / "pilot.png"
    checks = draw(data, svg, png)
    print(json.dumps({"svg": str(svg), "png": str(png), **checks}, indent=1))


if __name__ == "__main__":
    main()
