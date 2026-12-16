"""Build one blind reading sheet from the sample and the planted items.

The sheet carries only opaque ids and the text a reader judges. The labels file
beside it carries, per opaque id, whether the item came from the sample or from
the planted set, its known label when planted, and the real name it was drawn
from. Keeping the two apart is what makes the reading blind: the reader is
handed the sheet, and the labels are joined only after every verdict is
written.

Order is shuffled with a fixed seed, and planted items are spread through the
sheet rather than grouped, so a reader that drifts part way through does not
drift through them all at once.
"""

from __future__ import annotations

import argparse
import json
import random


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", required=True, help="accepted names with text")
    ap.add_argument("--plants", required=True, help="planted items with labels")
    ap.add_argument("--out", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--seed", type=int, default=20261216)
    args = ap.parse_args()

    sample = json.load(open(args.sample))
    plants = json.load(open(args.plants))
    rng = random.Random(args.seed)

    entries = []
    for item in sample["items"]:
        entries.append(
            {
                "kind": "sample",
                "label": None,
                "class": None,
                "name": item["name"],
                "path": item.get("path"),
                "description": item.get("description") or "",
                "documentation": item.get("documentation") or "",
                "unit": item.get("unit") or "(none)",
                "domain": item.get("domain") or "unclassified",
            }
        )
    for item in plants["items"]:
        entries.append({"kind": "planted", **item})

    rng.shuffle(entries)

    width = max(3, len(str(len(entries))))
    sheet = {"seed": args.seed, "items": []}
    labels = {}
    for n, entry in enumerate(entries, 1):
        opaque = f"item-{n:0{width}d}"
        labels[opaque] = {
            "kind": entry["kind"],
            "label": entry["label"],
            "class": entry["class"],
            "name": entry["name"],
            "path": entry.get("path"),
        }
        sheet["items"].append(
            {
                "id": opaque,
                "name": entry["name"],
                "description": entry["description"],
                "documentation": entry["documentation"],
                "unit": entry["unit"],
                "domain": entry["domain"],
            }
        )

    json.dump(sheet, open(args.out, "w"), indent=1)
    json.dump(
        {
            "seed": args.seed,
            "sample": len(sample["items"]),
            "planted": len(plants["items"]),
            "labels": labels,
        },
        open(args.labels, "w"),
        indent=1,
    )
    print(
        f"sheet {len(sheet['items'])} items: {len(sample['items'])} sample, {len(plants['items'])} planted"
    )


if __name__ == "__main__":
    main()
