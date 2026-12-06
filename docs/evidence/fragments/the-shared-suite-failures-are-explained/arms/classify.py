#!/usr/bin/env python3
"""Read the arm logs and classify the base arm's failing ids.

Every arm log carries a header block, the pytest output, and a final bare
``EXIT=<code>`` line. An arm is readable only when it reached its summary line
and carries that EXIT line.

Each factor arm differs from the base arm in exactly one condition:

    arm          factor changed from base
    logdir       the CLI log directory under $HOME writable, home otherwise read-only
    home-rw      $HOME writable (base: read-only, as the worker fence mounts /home)
    tmp-rw       /tmp writable  (base: read-only tmpfs, as the fence mounts /tmp)
    archive      measurement tree is a git archive with no .git (base: real checkout)
    open         no fence at all (tmp rw, home rw) — the residual arm

An id that passes in a factor arm while the base arm fails it is attributed to
that arm, in this list's order of specificity; an id no factor arm clears is
unexplained, and is reported as such rather than assigned a default.

usage: classify.py [prefix] [out.json]
       python3 arms/classify.py f-          (the faithful-ISN family)
       python3 arms/classify.py calibration-

The script locates itself, so it reads the arm logs beside it and runs from a
checkout as well as from the run directory. ``emit_evidence.py`` imports this
module for both the reading and the classification, so one engine owns them.
"""

from __future__ import annotations

import json
import pathlib
import re
import sys

ARMS = pathlib.Path(__file__).resolve().parent
LOG_DIR = ARMS / "logs" if (ARMS / "logs").is_dir() else ARMS

FACTORS = [
    {
        "arm": "logdir",
        "class": "sandbox artefact",
        "cause": "read-only $HOME under the worker fence",
        "mechanism": (
            "iter_codex.cli.logging.get_log_dir() calls Path.mkdir() on "
            "$HOME/.local/share/iter-codex/logs; with /home mounted read-only "
            "that raises OSError(30, 'Read-only file system') and CliRunner "
            "reports exit code 1 before the command body runs"
        ),
    },
    {
        "arm": "home-rw",
        "class": "sandbox artefact",
        "cause": "read-only $HOME under the worker fence",
        "mechanism": (
            "the same Path.mkdir() succeeds once $HOME is writable; this arm also "
            "substitutes an empty home, so failures it adds are its own artefact"
        ),
    },
    {
        "arm": "tmp-rw",
        "class": "sandbox artefact",
        "cause": "read-only /tmp under the worker fence",
        "mechanism": (
            "a test that writes under /tmp raises OSError(30, 'Read-only file "
            "system') until the mount is writable"
        ),
    },
    {
        "arm": "archive",
        "class": "measurement-tree artefact",
        "cause": "the measurement tree is not a Git checkout",
        "mechanism": (
            "the arm replaces the tree with git archive output, so an id that clears "
            "only there reads the checkout's .git"
        ),
    },
    {
        "arm": "open",
        "class": "sandbox artefact",
        "cause": "the worker fence as a whole",
        "mechanism": (
            "removing the fence entirely clears the id, so its cause is one of the "
            "fence's conditions rather than the tree or the tests"
        ),
    },
]

SUMMARY_RE = re.compile(r"^=+ (.*) =+$")
SUMMARY_WORDS = re.compile(r"\b(passed|failed|error|no tests ran)\b")
FAILED_RE = re.compile(r"^(FAILED|ERROR) (\S+)")


def find_docs_root(start: pathlib.Path) -> pathlib.Path | None:
    """The repository's ``docs`` directory, located by walking up from a file path."""
    for parent in (start, *start.parents):
        if (parent / "docs/evidence/fragments").is_dir():
            return parent / "docs"
    return None


def _summary(lines: list[str]) -> str | None:
    summary = None
    for line in lines:
        match = SUMMARY_RE.match(line)
        if match and SUMMARY_WORDS.search(match.group(1)):
            summary = match.group(1)
    return summary


def _header(lines: list[str]) -> dict[str, str]:
    header = {
        line.split(":", 1)[0].lstrip("# ").strip(): line.split(":", 1)[1].strip()
        for line in lines[:8]
        if line.startswith("# ") and ":" in line
    }
    revision = header.get("revision")
    if revision and " " in revision:
        # The leading line carries the revision, the tree and the command; the
        # revision is its first token and the other two are its other fields.
        header["revision"] = revision.split()[0]
        for key in ("tree", "command"):
            match = re.search(rf"\b{key}=(.+?)(?=\s(?:tree|command)=|$)", revision)
            if match and key not in header:
                header[key] = match.group(1)
    return header


def read_arm(path: pathlib.Path) -> dict:
    if not path.exists():
        return {
            "path": str(path),
            "readable": False,
            "reason": "log absent",
            "ids": set(),
            "reported": [],
            "summary": None,
            "header": {},
            "lines": [],
        }
    lines = path.read_text(errors="replace").splitlines()
    exit_line = next((ln.strip() for ln in reversed(lines) if ln.strip()), None)
    summary = _summary(lines)
    reported = [m.group(2) for m in (FAILED_RE.match(ln) for ln in lines) if m]
    return {
        "path": str(path),
        "exit": exit_line,
        "readable": bool(summary and exit_line and exit_line.startswith("EXIT=")),
        "ids": set(reported),
        "reported": reported,
        "summary": summary,
        "header": _header(lines),
        "lines": lines,
    }


def load_arms(prefix: str = "f-") -> tuple[dict, dict]:
    """Read the base arm and every factor arm of a family from the log directory."""
    base = read_arm(LOG_DIR / f"{prefix}base.log")
    arms = {
        factor["arm"]: read_arm(LOG_DIR / f"{prefix}{factor['arm']}.log")
        for factor in FACTORS
    }
    return base, arms


def classify_ids(base: dict, arms: dict) -> dict[str, dict]:
    """Attribute every base-arm failing id to the one factor arm that clears it.

    Returns one entry per id: the arm where it passes, that arm's class, cause and
    mechanism, and every arm that clears it. An id no readable factor arm clears
    gets ``arm: None`` and is reported as unexplained rather than defaulted.
    """
    attribution = {}
    for fid in sorted(base["ids"]):
        clearing = [
            factor["arm"]
            for factor in FACTORS
            if arms[factor["arm"]]["readable"] and fid not in arms[factor["arm"]]["ids"]
        ]
        assigned = next(
            (factor for factor in FACTORS if factor["arm"] in clearing), None
        )
        attribution[fid] = {
            "clears_in": clearing,
            "arm": assigned["arm"] if assigned else None,
            "class": assigned["class"] if assigned else "unexplained",
            "cause": assigned["cause"]
            if assigned
            else "no single-factor arm clears this id",
            "mechanism": assigned["mechanism"] if assigned else "",
        }
    return attribution


def unexplained_ids(attribution: dict[str, dict]) -> list[str]:
    return [fid for fid, entry in attribution.items() if entry["arm"] is None]


def short(fid: str) -> str:
    return fid.removeprefix("tests/standard_names/")


def main(argv: list[str]) -> int:
    prefix = argv[1] if len(argv) > 1 else "f-"
    docs_root = find_docs_root(ARMS)
    if docs_root is None:
        print("no docs/evidence/fragments above this file", file=sys.stderr)
        return 2
    record = (
        docs_root / "evidence/fragments/names-follow-the-rules/catalog-reading.json"
    )
    recorded = [
        f for f in json.loads(record.read_text())["suite"]["head"]["failure_ids"] if f
    ]
    rec_set = set(recorded)

    base, arms = load_arms(prefix)
    attribution = classify_ids(base, arms)
    out = (
        pathlib.Path(argv[2])
        if len(argv) > 2
        else ARMS.parent
        / f"classification{'-' + prefix.rstrip('-') if prefix else ''}.json"
    )
    result = {
        "family": prefix or "mixed-vocabulary",
        "recorded_count": len(recorded),
        "arms": {
            "base": {
                k: v for k, v in base.items() if k not in {"ids", "reported", "lines"}
            },
            **{
                name: {
                    k: v
                    for k, v in arm.items()
                    if k not in {"ids", "reported", "lines"}
                }
                for name, arm in arms.items()
            },
        },
        "base_failure_count": len(base["ids"]),
        "overlap": sorted(base["ids"] & rec_set),
        "overlap_count": len(base["ids"] & rec_set),
        "only_in_base": sorted(base["ids"] - rec_set),
        "only_in_recorded": sorted(rec_set - base["ids"]),
        "attribution": attribution,
        "unexplained": unexplained_ids(attribution),
    }
    out.write_text(json.dumps(result, indent=2) + "\n")
    brief = {k: v for k, v in result.items() if k not in {"attribution", "overlap"}}
    brief["overlap_count"] = result["overlap_count"]
    print(json.dumps(brief, indent=2))
    print(f"attribution -> {out}")
    from collections import Counter

    print(Counter(entry["arm"] or "unexplained" for entry in attribution.values()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
