"""Coverage of JT-60SA graph signals and declared units per database.

Reads the census JSON beside it and writes one SVG.
"""
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
DATA = HERE / "jt60sa-discovery-completion-s51-coverage.json"
OUT = Path(__file__).resolve().parents[3] / "figures" / "jt60sa-discovery-completion" / "jt60sa-discovery-completion-s51" / "signal-coverage.svg"

SIGNAL = "#929292"      # population
UNIT = "#1f6feb"        # the subset the figure is about
LABEL = "#333333"

rows = json.loads(DATA.read_text())["coverage"]
labels = {"edas": "EDDB", "UDDB": "UDDB", "LCDB": "LCDB",
          "EQDB": "EQDB records", "G-EQDSK": "G-EQDSK fields"}
order = ["edas", "UDDB", "LCDB", "EQDB", "G-EQDSK"]
by_db = {r["database"]: r for r in rows}

plt.style.use(Path.home() / ".config/matplotlib/stylelib/data-ink.mplstyle")
fig, ax = plt.subplots(figsize=(14, 7.2))
y = list(range(len(order)))[::-1]
signals = [by_db[k]["signals"] for k in order]
units = [by_db[k]["with_unit"] for k in order]

ax.barh([p + 0.18 for p in y], signals, height=0.34, color=SIGNAL,
        label="signals in graph", zorder=2)
ax.barh([p - 0.18 for p in y], units, height=0.34, color=UNIT,
        label="with a declared unit", zorder=3)

for pos, value in zip([p + 0.18 for p in y], signals):
    ax.text(value * 1.35, pos, f"{value:,}", va="center", fontsize=14, color=LABEL)
for pos, value in zip([p - 0.18 for p in y], units):
    ax.text(max(value, 1) * 1.35, pos, f"{value:,}", va="center", fontsize=14, color=UNIT)

ax.set_xscale("log")
ax.set_xlim(1, 30000)
ax.set_yticks(y)
ax.set_yticklabels([labels[k] for k in order], fontsize=14)
ax.set_xlabel("count [-] (log scale)", fontsize=16)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.legend(frameon=False, fontsize=14, loc="lower right")
fig.tight_layout()
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT)
svg = OUT.read_text()
svg = re.sub(r'width="[^"]+" height="[^"]+"', 'width="31.1cm" height="16cm"', svg, count=1)
OUT.write_text(svg)
fig.savefig(Path("/tmp/39486-fleet-1319168/signal-coverage.png"), dpi=200)
print(OUT)
