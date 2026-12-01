#!/usr/bin/env python3
"""Classify the base arm's failing ids against the single-factor arms.

Every arm log carries a header block, the pytest output, and a final bare
``EXIT=<code>`` line. An arm is readable only when it reached its summary line
and carries that EXIT line.

Each arm differs from the base arm in exactly one factor:

    arm          factor changed from base
    home-rw      $HOME writable (base: read-only, as the worker fence mounts /home)
    tmp-rw       /tmp writable  (base: read-only tmpfs, as the fence mounts /tmp)
    archive      measurement tree is a git archive with no .git (base: real checkout)
    open         no fence at all (tmp rw, home rw) — the residual arm

The installed ISN vocabulary revision is held at the pre-refactor revision in
every arm of a family; the ``isn-current`` arm is the environment-skew probe and
does not collect at all.

An id that passes only when a factor changes is attributed to that factor; an id
still failing in ``open`` is a stale test or a product defect and is quoted for
hand classification.

usage: classify.py [prefix]     (prefix "f-" for the faithful-ISN family)
"""
from __future__ import annotations

import json
import pathlib
import re
import sys

RUN = pathlib.Path(
    "/home/ITER/mcintos/.config/reckon/crew/runs/"
    "r-20261201T033254456022-the-shared-suite-failures-are-explained-s1"
)
LOGS = RUN / "arms" / "logs"
RECORD = pathlib.Path(
    "/home/ITER/mcintos/Code/.reckon-worktrees/imas-codex-c994bf55fb01/"
    "8e101d1f-e306-47cb-a56a-48cba5e5c742/the-shared-suite-failures-are-explained-s1/"
    "docs/evidence/fragments/names-follow-the-rules/catalog-reading.json"
)

FACTORS = [
    ("logdir", "sandbox artefact: the CLI log directory under $HOME is not writable"),
    ("home-rw", "sandbox artefact: read-only $HOME (CLI log directory)"),
    ("tmp-rw", "sandbox artefact: read-only /tmp"),
    ("archive", "measurement-tree artefact: needs a Git checkout"),
    ("open", "no fence at all"),
]

SUMMARY_RE = re.compile(r"^(=+ .*(passed|failed|error).* in .*s.*=+|no tests ran.*)$")
FAILED_RE = re.compile(r"^(FAILED|ERROR) (\S+)")


def read_arm(path: pathlib.Path) -> dict:
    if not path.exists():
        return {"path": str(path), "readable": False, "reason": "log absent", "ids": set()}
    lines = path.read_text(errors="replace").splitlines()
    exit_line = next((ln.strip() for ln in reversed(lines) if ln.strip()), None)
    completed = any(SUMMARY_RE.match(ln) for ln in lines)
    ids = {m.group(2) for m in (FAILED_RE.match(ln) for ln in lines) if m}
    return {
        "path": str(path),
        "exit": exit_line,
        "readable": bool(completed and exit_line and exit_line.startswith("EXIT=")),
        "ids": ids,
    }


def short(fid: str) -> str:
    return fid.removeprefix("tests/standard_names/")


def main() -> int:
    prefix = sys.argv[1] if len(sys.argv) > 1 else ""
    base = read_arm(LOGS / f"{prefix}base.log")
    arms = {name: read_arm(LOGS / f"{prefix}{name}.log") for name, _ in FACTORS}
    recorded = [f for f in json.loads(RECORD.read_text())["suite"]["head"]["failure_ids"] if f]
    rec_set = set(recorded)

    base_ids = base["ids"]
    attribution, unexplained = {}, []
    for fid in sorted(base_ids):
        clearing, assigned = [], None
        for name, cause in FACTORS:
            if arms[name]["readable"] and fid not in arms[name]["ids"]:
                clearing.append(name)
                if assigned is None:
                    assigned = (name, cause)
        if assigned is None:
            unexplained.append(fid)
        attribution[fid] = {
            "clears_in": clearing,
            "arm": assigned[0] if assigned else None,
            "cause": assigned[1] if assigned else None,
        }

    result = {
        "family": prefix or "mixed-vocabulary",
        "recorded_revision": "1e851ee9e6a3d28e7fcc85be7c7517c3d05e9f6c",
        "recorded_count": len(recorded),
        "arms": {
            "base": {k: v for k, v in base.items() if k != "ids"},
            **{n: {k: v for k, v in a.items() if k != "ids"} for n, a in arms.items()},
        },
        "base_failure_count": len(base_ids),
        "overlap": sorted(base_ids & rec_set),
        "overlap_count": len(base_ids & rec_set),
        "only_in_base": sorted(base_ids - rec_set),
        "only_in_recorded": sorted(rec_set - base_ids),
        "attribution": attribution,
        "unexplained": unexplained,
    }
    out = RUN / "arms" / f"classification{'-' + prefix.rstrip('-') if prefix else ''}.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    brief = {k: v for k, v in result.items() if k not in {"attribution", "overlap"}}
    brief["overlap_count"] = result["overlap_count"]
    print(json.dumps(brief, indent=2))
    print(f"attribution -> {out}")
    from collections import Counter
    print(Counter((a["arm"] or "unexplained") for a in attribution.values()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())