"""Draw the held-out reading of each seat measured beside §9's.

Two figures, one per seat, from the committed records:

* the physics-domain seat on names of a quantity evaluated at a diagnostic's
  measurement position — its recall on each label of the held-out half, and the
  probability it gave its own choice for each held-out name;
* the source-text seat on labelled contradictory and sound source texts — every
  held-out text placed by the probability it was called contradictory, and the
  two rates at the fitted bar against the one-in-twenty budget.

Each figure is drawn once, checked for text off the canvas and overlapping
labels, and written as one SVG (canvas declared in centimetres) and one PNG for
inspection.

    UV_PROJECT_ENVIRONMENT=<repo>/.venv PYTHONPATH=<repo> \\
        python docs/evidence/fragments/sn-full-dd-continuation/measurement-seats-figure.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
FIGURES = REPO / "docs/figures/sn-full-dd-continuation/sn-full-dd-continuation-s15"
DOMAIN = HERE / "measurement-position-seat-results.json"
TEXT = HERE / "contradiction-fit-results.json"

MEASURED = "#2a6fb0"
REFERENCE = "#929292"
LIMIT = "#c0392b"
INK = "#4a4a4a"


def style() -> None:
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
            f"figure rejected: text outside the canvas {outside}; "
            f"overlapping labels {collisions}"
        )
    return {
        "texts_checked": len(boxes),
        "outside_canvas": 0,
        "overlapping_labels": 0,
        "canvas_px": f"{width}x{height}",
    }


def declare_canvas_cm(svg: Path) -> None:
    text = svg.read_text()
    width_cm, height_cm = 35.56, 18.29
    text = re.sub(
        r'(<svg[^>]*?)width="[^"]*" height="[^"]*"',
        rf'\1width="{width_cm}cm" height="{height_cm}cm"',
        text,
        count=1,
    )
    svg.write_text(text)


def draw_domain() -> dict:
    import matplotlib.pyplot as plt

    payload = json.loads(DOMAIN.read_text(encoding="utf-8"))
    held = payload["readings"]["validation"]
    records = [
        r
        for r in payload["records"]
        if r["split"] == "validation" and r["label_reachable"] and r["probability"]
    ]
    recalls = held["recall_by_label"]
    counts = held["count_by_label"]
    order = sorted(recalls, key=lambda label: (-recalls[label], label))

    fig, axes = plt.subplots(1, 2, figsize=(14, 7.2))
    labels: list = []

    ax = axes[0]
    positions = range(len(order))
    ax.bar(
        list(positions),
        [recalls[label] for label in order],
        color=[MEASURED if recalls[label] == 1.0 else REFERENCE for label in order],
        width=0.62,
        zorder=3,
    )
    for index, label in enumerate(order):
        labels.append(
            ax.text(
                index,
                recalls[label] + 0.03,
                f"{counts[label]}",
                ha="center",
                va="bottom",
                color=INK,
                fontsize=14,
            )
        )
    ax.set_ylim(0, 1.48)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_ylabel("recall on the held-out half")
    ax.set_xticks(list(positions), [label.replace("_", " ") for label in order])
    for tick in ax.get_xticklabels():
        tick.set_rotation(20)
        tick.set_ha("right")
    labels.append(
        ax.text(
            -0.42,
            1.44,
            f"balanced accuracy {held['balanced_accuracy']:.3f} "
            f"[{held['balanced_accuracy_interval'][0]:.3f}, "
            f"{held['balanced_accuracy_interval'][1]:.3f}]"
            f"  ·  {held['names']} names",
            color=MEASURED,
            fontsize=14,
            va="top",
        )
    )
    labels.append(
        ax.text(
            -0.42,
            1.33,
            "the whole seat overall, before this set: 0.917",
            color=REFERENCE,
            fontsize=14,
            va="top",
        )
    )

    ax = axes[1]
    for index, label in enumerate(("correct", "wrong")):
        rows = [r for r in records if r["correct"] == (label == "correct")]
        ax.scatter(
            [r["probability"] for r in rows],
            [index + (i % 7 - 3) * 0.045 for i, r in enumerate(rows)],
            s=46,
            color=MEASURED if label == "correct" else REFERENCE,
            zorder=3,
            label=label,
        )
    ax.axvline(payload["bar"], color=INK, linestyle=":", linewidth=1.2, zorder=2)
    axes_label = ax.annotate(
        f"bar {payload['bar']:.2f}",
        (payload["bar"], 1.42),
        xytext=(4, 0),
        textcoords="offset points",
        color=INK,
        fontsize=14,
    )
    labels.append(axes_label)
    ax.set_yticks([0, 1], ["correct", "wrong"])
    ax.set_ylim(-0.6, 1.6)
    ax.set_xlim(0, 1.02)
    ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.5", "0.75", "1"])
    ax.set_xlabel("probability the seat gave its own choice")
    ax.legend(frameon=False, loc="lower left")

    fig.tight_layout()
    return {"figure": fig, "labels": labels, "name": "domain-measurement-position"}


def draw_text() -> dict:
    import matplotlib.pyplot as plt

    payload = json.loads(TEXT.read_text(encoding="utf-8"))
    bar = payload["bar"]
    rows = [r for r in payload["rows"] if r["split"] == "validation"]
    rows.sort(key=lambda r: r["probability"])

    fig, axes = plt.subplots(1, 2, figsize=(14, 7.2))
    labels: list = []

    ax = axes[0]
    anchored: dict = {}
    for label, colour in (("sound", REFERENCE), ("contradictory", MEASURED)):
        subset = sorted(
            (r for r in rows if r["label"] == label), key=lambda r: r["probability"]
        )
        total = len(subset)
        xs = [r["probability"] for r in subset]
        ys = [(i + 1) / total for i in range(total)]
        anchored[label] = {r["id"]: (xs[i], ys[i]) for i, r in enumerate(subset)}
        ax.step(
            xs, ys, where="post", color=colour, linewidth=2.6, label=label, zorder=3
        )
    ax.axvline(bar, color=INK, linestyle=":", linewidth=1.2, zorder=2)
    labels.append(
        ax.annotate(
            f"bar {bar:.2f}",
            (bar, 1.02),
            xytext=(4, 0),
            textcoords="offset points",
            color=INK,
            fontsize=14,
            va="bottom",
        )
    )
    false_alarms = [
        r for r in rows if r["label"] == "sound" and r["probability"] >= bar
    ]
    for row in false_alarms:
        x, y = anchored["sound"][row["id"]]
        ax.plot([x], [y], marker="o", markersize=9, color=LIMIT, zorder=5)
        labels.append(
            ax.annotate(
                f"false alarm ({row['probability']:.2f})",
                (x, y),
                xytext=(10, -14),
                textcoords="offset points",
                color=LIMIT,
                fontsize=14,
                va="center",
            )
        )
    ax.set_ylim(0, 1.16)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.5", "0.75", "1"])
    ax.set_ylabel("share of the labelled set")
    ax.set_xlim(0, 1.05)
    ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.5", "0.75", "1"])
    ax.set_xlabel("probability the text contradicts itself")
    ax.legend(frameon=False, loc="upper right")

    ax = axes[1]
    entries = [
        (
            "recall, calibration",
            payload["calibration_at_bar"]["recall"],
            payload["calibration_at_bar"]["recall_interval"],
            MEASURED,
        ),
        (
            "recall, held out",
            payload["validation_at_bar"]["recall"],
            payload["validation_at_bar"]["recall_interval"],
            MEASURED,
        ),
        (
            "false alarms, calibration",
            payload["calibration_at_bar"]["false_alarm_rate"],
            payload["calibration_at_bar"]["false_alarm_interval"],
            REFERENCE,
        ),
        (
            "false alarms, held out",
            payload["validation_at_bar"]["false_alarm_rate"],
            payload["validation_at_bar"]["false_alarm_interval"],
            REFERENCE,
        ),
    ]
    for index, (_name, value, interval, colour) in enumerate(entries):
        ax.plot([index, index], interval, color=colour, linewidth=1.2, zorder=2)
        ax.plot([index], [value], marker="o", markersize=8, color=colour, zorder=4)
        labels.append(
            ax.annotate(
                f"{value:.2f}",
                (index, value),
                xytext=(8, 8),
                textcoords="offset points",
                color=colour,
                fontsize=14,
            )
        )
    ax.axhline(0.05, color=LIMIT, linestyle=":", linewidth=1.2, zorder=1)
    labels.append(
        ax.annotate(
            "one in twenty",
            (3.45, 0.05),
            xytext=(0, 4),
            textcoords="offset points",
            color=LIMIT,
            fontsize=14,
            ha="right",
        )
    )
    ax.set_xticks(range(len(entries)), [name for name, *_ in entries])
    for tick in ax.get_xticklabels():
        tick.set_rotation(20)
        tick.set_ha("right")
    ax.set_ylim(0, 1.08)
    ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.5", "0.75", "1"])
    ax.set_ylabel("rate at the fitted bar")

    fig.tight_layout()
    return {"figure": fig, "labels": labels, "name": "source-text"}


def write(drawn: dict) -> dict:
    import matplotlib.pyplot as plt

    FIGURES.mkdir(parents=True, exist_ok=True)
    svg = FIGURES / f"{drawn['name']}.svg"
    png = FIGURES / f"{drawn['name']}.png"
    check = figure_checks(drawn["figure"], drawn["labels"])
    drawn["figure"].savefig(svg, format="svg")
    drawn["figure"].savefig(png, dpi=200)
    plt.close(drawn["figure"])
    declare_canvas_cm(svg)
    return {
        "svg": str(svg.relative_to(REPO)),
        "png": str(png.relative_to(REPO)),
        **check,
    }


def main() -> None:
    style()
    out = {"domain": write(draw_domain()), "text": write(draw_text())}
    print(json.dumps(out, indent=1))
    (HERE / "measurement-seats-figure.json").write_text(
        json.dumps(out, indent=1, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
