"""Read the measurement-position names blind, one independent reader.

Each reader is given the name, its description, its documentation, its unit,
its Data Dictionary source paths, and the full physics-domain list, and answers
with the one domain the quantity itself belongs to. The sheet carries no stored
domain and no source-path domain, so a label cannot copy the answer the seat
under test would give; the truth file is never opened here.

    UV_PROJECT_ENVIRONMENT=<repo>/.venv PYTHONPATH=<repo> \
        python docs/evidence/fragments/sn-full-dd-continuation/measurement-position-read.py \
        --model google/gemini-4-hydrogen --out measurement-position-labels-gemini.json
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
SHEET = HERE / "measurement-position-reader-sheet.json"
REPO = Path(__file__).resolve().parents[4]

CHAT = "https://openrouter.ai/api/v1/chat/completions"

SYSTEM = """You classify standard names in a fusion data dictionary by physics domain.

Each item gives a standard name, its description, its documentation, its unit \
and the Data Dictionary paths the name is derived from. Choose the one physics \
domain that the QUANTITY ITSELF belongs to. The Data Dictionary path tells you \
where the quantity is stored, which may be a diagnostic's own structure; the \
question is what the quantity measures, not which diagnostic carries it. A \
flux, coordinate, angle or field evaluated at a diagnostic's measurement \
position belongs to the physics of that quantity, not to the diagnostic.

Answer with one JSON object and nothing else:
{"domain": "<one domain from the list>", "reason": "one sentence"}

Use exactly one spelling from the domain list."""

USER = """Domains:
{domains}

Item:
name: {name}
description: {description}
documentation: {documentation}
unit: {unit}
source paths:
{sources}

Choose the one physics domain the quantity belongs to and reply with the JSON object."""


def api_key() -> str:
    key = os.environ.get("OPENROUTER_API_KEY_ITER_CODEX")
    if key:
        return key
    env = REPO / ".env"
    for line in env.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("OPENROUTER_API_KEY_ITER_CODEX="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("OPENROUTER_API_KEY_ITER_CODEX not set and not in .env")


def call(model: str, key: str, item: dict, domains: list[str]) -> dict:
    sources = "\n".join(
        f"  - {row['path']} (IDS {row['ids']})" for row in item["source_paths"]
    )
    body = {
        "model": model,
        "temperature": 0.0,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {
                "role": "user",
                "content": USER.format(
                    domains="\n".join(f"- {d}" for d in domains),
                    sources=sources,
                    **{
                        k: item[k]
                        for k in ("name", "description", "documentation", "unit")
                    },
                ),
            },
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
    answer = json.loads(text[start : end + 1])
    domain = str(answer.get("domain") or "").strip()
    if domain not in domains:
        raise ValueError(f"domain {domain!r} is not in the list")
    usage = data.get("usage") or {}
    return {
        "domain": domain,
        "reason": str(answer.get("reason") or "")[:300],
        "_cost": float(usage.get("cost") or 0.0),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    key = api_key()
    sheet = json.loads(SHEET.read_text(encoding="utf-8"))
    domains = sheet["domains"]
    items = sheet["items"][: args.limit] if args.limit else sheet["items"]
    out: list[dict] = []
    cost = 0.0
    unreadable: list[str] = []
    done = 0
    lock = threading.Lock()
    target = HERE / args.out

    def write() -> None:
        """Write what is read so far, so a killed run still leaves its answers."""
        with lock:
            payload = {
                "model": args.model,
                "sheet": SHEET.name,
                "complete": done == len(items),
                "read": done,
                "cost_usd": round(cost, 6),
                "unreadable": list(unreadable),
                "answers": sorted(out, key=lambda row: row["id"]),
            }
            tmp = target.with_suffix(".tmp")
            tmp.write_text(
                json.dumps(payload, indent=1, sort_keys=True) + "\n", encoding="utf-8"
            )
            tmp.replace(target)

    def read_one(index: int, item: dict) -> None:
        nonlocal cost, done
        answer = None
        for attempt in (1, 2):
            try:
                answer = call(args.model, key, item, domains)
                break
            except (urllib.error.URLError, ValueError, KeyError, TimeoutError) as exc:
                if attempt == 2:
                    answer = {
                        "domain": None,
                        "reason": str(exc)[:200],
                        "_cost": 0.0,
                        "unreadable": True,
                    }
                else:
                    time.sleep(2)
        spent = answer.pop("_cost", 0.0)
        answer["id"] = item["id"]
        with lock:
            cost += spent
            out.append(answer)
            if answer.get("unreadable"):
                unreadable.append(item["id"])
            done += 1
            if done % 5 == 0 or done == len(items):
                print(f"{done}/{len(items)} cost={cost:.4f}", flush=True)
        write()

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [
            pool.submit(read_one, index, item) for index, item in enumerate(items)
        ]
        for future in concurrent.futures.as_completed(futures):
            future.result()

    write()
    print(
        f"wrote {args.out}: {len(out)} answers, ${cost:.4f}, {len(unreadable)} unreadable"
    )


if __name__ == "__main__":
    main()
