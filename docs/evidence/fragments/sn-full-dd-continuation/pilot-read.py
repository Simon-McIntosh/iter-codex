"""Read standard names blind, one independent reader over one reading sheet.

The sheet carries the sample and the planted items together, each with an
opaque id, so a reader cannot tell which is which and the planted items can be
scored against their known labels afterwards without entering the sample's
counts. This script knows only the ids and the text: it never reads the labels,
so the reading is blind by construction rather than by instruction.

Each item is judged on its own: whether the name, description, documentation
and unit agree with each other and with the quantity they claim to describe.
The prompt asks for a verdict, a class when defective, and a one-line reason,
and parses a strict JSON reply. A reply that does not parse is retried once and
then recorded as unreadable, which is reported and not counted as sound.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.error
import urllib.request

CHAT = "https://openrouter.ai/api/v1/chat/completions"

CLASSES = [
    "unit",
    "sign_or_axis",
    "contradicts_description",
    "self_contradictory",
    "vague_or_template",
    "wrong_domain",
    "other",
]

SYSTEM = f"""You audit standard names for a fusion data dictionary.

Each item gives a standard name, its description, its documentation and its \
unit. Judge whether the four agree with each other and with the quantity the \
name claims to name. A sound item is one a careful reader could use to label \
data without being misled.

Look for these defects:
- unit: the unit contradicts the name, the description or the documentation, \
or is missing where a quantity has one.
- sign_or_axis: the name or description names a different sign, component, \
axis or coordinate than the documentation states.
- contradicts_description: the documentation describes a different quantity, \
a different physical situation or a different dependence than the description.
- self_contradictory: the documentation contradicts itself.
- vague_or_template: the name is a template or a placeholder that does not say \
which quantity it names.
- wrong_domain: the item is filed under a physics domain that the quantity \
does not belong to.
- other: a defect of another kind, named in your reason.

Reply with one JSON object and nothing else:
{{"verdict": "sound" | "defective", "class": one of {json.dumps(CLASSES)} or null when sound, \
"reason": "one sentence"}}

Be strict about real contradictions and silent about style. A terse but correct \
item is sound."""

USER = """Item:
name: {name}
description: {description}
documentation: {documentation}
unit: {unit}
physics domain: {domain}

Read it and reply with the JSON object."""


def call(model: str, key: str, item: dict, temperature: float) -> dict:
    body = {
        "model": model,
        "temperature": temperature,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": USER.format(**item)},
        ],
    }
    req = urllib.request.Request(
        CHAT,
        data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.load(resp)
    text = (data["choices"][0]["message"].get("content") or "").strip()
    if text.startswith("```"):
        text = text.split("```")[1]
        text = text[4:] if text.startswith("json") else text
    start, end = text.find("{"), text.rfind("}")
    verdict = json.loads(text[start : end + 1])
    if verdict.get("verdict") not in {"sound", "defective"}:
        raise ValueError(f"bad verdict {verdict!r}")
    if verdict["verdict"] == "defective" and verdict.get("class") not in CLASSES:
        verdict["class"] = "other"
    usage = data.get("usage") or {}
    verdict["_cost"] = float(usage.get("cost") or 0.0)
    return verdict


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheet", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    key = os.environ["OPENROUTER_API_KEY_ITER_CODEX"]
    sheet = json.load(open(args.sheet))
    items = sheet["items"][: args.limit] if args.limit else sheet["items"]
    out, cost, unreadable = [], 0.0, []
    for n, item in enumerate(items, 1):
        for attempt in (1, 2):
            try:
                verdict = call(args.model, key, item, args.temperature)
                break
            except (urllib.error.URLError, ValueError, KeyError, TimeoutError) as exc:
                if attempt == 2:
                    verdict = {
                        "verdict": "unreadable",
                        "class": None,
                        "reason": str(exc)[:200],
                        "_cost": 0.0,
                    }
                else:
                    time.sleep(2)
        cost += verdict.pop("_cost", 0.0)
        verdict["id"] = item["id"]
        out.append(verdict)
        if verdict["verdict"] == "unreadable":
            unreadable.append(item["id"])
        if n % 20 == 0:
            print(f"{n}/{len(items)} cost={cost:.4f}", flush=True)

    json.dump(
        {
            "model": args.model,
            "temperature": args.temperature,
            "cost": cost,
            "items": out,
        },
        open(args.out, "w"),
        indent=1,
    )
    print(f"done {len(out)} items cost={cost:.4f} unreadable={len(unreadable)}")


if __name__ == "__main__":
    main()
