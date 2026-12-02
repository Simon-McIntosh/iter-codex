"""Draw the DD path-domain census figures from the committed JSON."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt

from iter_codex.plotting import style

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
DATA = HERE / "dd-path-domain-review.json"
FIGDIR = ROOT / "docs/figures/domains-follow-the-physics/domains-follow-the-physics-s2"
MECHANISM_LABELS = {
    "inherited_from_parent": "inherited from parent",
    "llm_classified": "LLM classified",
    "jev_tree": "JEV tree",
    "deterministic_override": "deterministic override",
}
LOW_AGREEMENT = 0.25


def _label(bucket: dict) -> str:
    mechanism = bucket["mechanism"]
    if mechanism is None:
        return "no recorded mechanism"
    if bucket["kind"] == "recorded mechanism says none":
        return f"{mechanism} (mechanism says none)"
    return MECHANISM_LABELS.get(mechanism, mechanism.replace("_", " "))


def mechanism_figure(payload: dict) -> Path:
    buckets = payload["mechanism_buckets"]
    buckets = sorted(
        buckets, key=lambda b: (b["kind"] != "assigning mechanism", -b["paths"])
    )
    labels = [_label(b) for b in buckets]
    counts = [b["paths"] for b in buckets]
    colours = [
        style.SUBJECT if b["kind"] != "assigning mechanism" else style.REFERENCE
        for b in buckets
    ]
    figure, axis = plt.subplots(figsize=style.CANVAS)
    positions = range(len(buckets))
    axis.barh(list(positions), counts, color=colours, height=0.62)
    axis.set_yticks(list(positions))
    axis.set_yticklabels(labels)
    axis.invert_yaxis()
    axis.set_xlabel("DD paths carrying a physics domain")
    largest = max(counts)
    for index, count in enumerate(counts):
        axis.text(count + largest * 0.01, index, f"{count:,}", va="center", fontsize=14)
    axis.set_xlim(0, largest * 1.35)
    top = largest * 1.35
    step = max(1, int(10 ** (int(math.log10(top)) - 1) * 5))
    axis.set_xticks(list(range(0, int(top), step)))
    figure.subplots_adjust(left=0.30, right=0.97, top=0.96, bottom=0.10)
    for spine in ("top", "right"):
        axis.spines[spine].set_visible(False)
    path = FIGDIR / "mechanism_buckets.svg"
    style.save_figure(figure, path)
    plt.close(figure)
    return path


def agreement_figure(payload: dict) -> Path:
    rows = [r for r in payload["domain_agreement"] if r["path_name_pairs"]]
    rows = sorted(rows, key=lambda r: r["agreement_rate"])
    labels = [r["domain"] for r in rows]
    rates = [r["agreement_rate"] for r in rows]
    overall = payload["agreement_totals"]["rate"]
    colours = [
        style.SUBJECT if rate < LOW_AGREEMENT else style.REFERENCE for rate in rates
    ]
    figure, axis = plt.subplots(figsize=style.CANVAS)
    positions = range(len(rows))
    axis.barh(list(positions), rates, color=colours, height=0.7)
    axis.axvline(overall, color=style.REFERENCE, linestyle=":", linewidth=1.2)
    axis.text(
        overall + 0.015,
        len(rows) + 0.1,
        f"all domains {overall:.2f}",
        ha="left",
        va="bottom",
        fontsize=14,
        color="#333333",
    )
    axis.set_yticks(list(positions))
    axis.set_ylim(-0.7, len(rows) + 1.1)
    axis.set_yticklabels(labels, fontsize=11)
    axis.set_xlim(0, 1.0)
    axis.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    axis.set_xlabel("share of sourced names carrying the path's own domain")
    figure.subplots_adjust(left=0.34, right=0.97, top=0.94, bottom=0.10)
    for spine in ("top", "right"):
        axis.spines[spine].set_visible(False)
    path = FIGDIR / "domain_agreement.svg"
    style.save_figure(figure, path)
    plt.close(figure)
    return path


def main() -> None:
    payload = json.loads(DATA.read_text())
    style.use_style()
    written = [mechanism_figure(payload), agreement_figure(payload)]
    for path in written:
        print(path)


if __name__ == "__main__":
    sys.exit(main())
