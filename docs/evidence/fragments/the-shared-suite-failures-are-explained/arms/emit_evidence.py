#!/usr/bin/env python3
"""Emit attribution.html and attribution.json from the committed arm logs.

The script locates itself, reads the arm logs from the directory it lives in,
and writes the two evidence files into the fragment directory above it, so the
reconciliation is re-derivable from a checkout without the original run
directory.

usage:
    python3 docs/evidence/fragments/the-shared-suite-failures-are-explained/arms/emit_evidence.py

Inputs, all beside this file: ``f-base.log``, ``f-tmp-rw.log``,
``f-archive.log``, ``f-home-rw.log``, ``f-logdir.log``, ``f-open.log``,
``isn-current.log``, ``collect-main.tail`` and ``collect-worktree.tail``; plus
``docs/evidence/fragments/names-follow-the-rules/catalog-reading.json`` for the
recorded comparison set. Outputs: ``../attribution.json`` and
``../attribution.html``. Running the script on unchanged logs rewrites both
byte for byte.

options:
    --docs-root PATH  the repository's ``docs`` directory; by default it is
                      found by walking up from this file to the ancestor that
                      holds ``docs/evidence/fragments``
    --figure          also redraw ``docs/figures/.../failing-ids-by-arm.svg``.
                      Off by default: the SVG layout depends on the matplotlib
                      version, so redrawing on a different version rewrites the
                      committed figure. The figure is exported through
                      ``iter_codex.plotting.style.save_figure``, which refuses
                      clipped or overlapping labels.
    --check           build both files in memory and a temporary path, compare
                      bytes with the committed files, and exit non-zero on any
                      difference. This catches a hand edit; it writes nothing.

The per-id class, cause and showing arm come from ``classify.py`` beside this
file, which reads the same logs; an id no factor arm clears is reported as
unexplained rather than assigned a default.
"""

from __future__ import annotations

import argparse
import html
import json
import pathlib
import re
import shutil
import sys
import tempfile

import classify

ARMS = classify.ARMS
LOG_DIR = classify.LOG_DIR
FIG_NAME = "failing-ids-by-arm.svg"
find_docs_root = classify.find_docs_root

FRAG: pathlib.Path
FIG_DIR: pathlib.Path
RECORD: pathlib.Path

ARMS_META = [
    (
        "f-base",
        "base",
        "none — the fenced conditions reconstructed",
        "tmp ro, home ro",
        "the recorded conditions: read-only <code>/tmp</code>, read-only <code>$HOME</code>, real checkout",
    ),
    (
        "f-tmp-rw",
        "tmp-rw",
        "<code>/tmp</code> writable",
        "tmp rw, home ro",
        "only the <code>/tmp</code> mount changed",
    ),
    (
        "f-archive",
        "archive",
        "measurement tree is a <code>git archive</code>",
        "tmp ro, home ro, archive",
        "only the tree changed",
    ),
    (
        "f-home-rw",
        "home-rw",
        "<code>$HOME</code> writable (empty home)",
        "tmp ro, home rw",
        "only the <code>/home</code> mount changed; the arm also substitutes an empty home, so its residual failures are its own artefact",
    ),
    (
        "f-logdir",
        "logdir",
        "the CLI log directory writable, home otherwise read-only",
        "tmp ro, home ro except <code>~/.local/share/iter-codex/logs</code>",
        "only the log directory under an unchanged home changed",
    ),
    ("f-open", "open", "no fence at all", "tmp rw, home rw", "the residual arm"),
    (
        "isn-current",
        "isn-current",
        "the installed ISN vocabulary instead of the pre-refactor one",
        "tmp ro, home ro",
        "the environment-skew probe; it does not collect",
    ),
]


def arm_log(name: str) -> pathlib.Path:
    return LOG_DIR / f"{name}.log"


def section_bodies(lines: list[str]) -> dict[str, list[str]]:
    """Map each pytest failure section's test name to the lines of its traceback."""
    # pytest pads a section header with underscores to the terminal width and
    # truncates the padding rather than the name, so a long name leaves one
    hdr = re.compile(r"^_+ (.+?) _+$")
    out, name, body = {}, None, []
    for ln in lines:
        m = hdr.match(ln)
        if m:
            if name:
                out[name] = body
            name, body = m.group(1), []
        elif name is not None:
            body.append(ln)
    if name:
        out[name] = body
    return out


def section_evidence(lines: list[str]) -> dict[str, str]:
    """Map a pytest section name to its first decisive error line."""
    return {name: _pick(body) for name, body in section_bodies(lines).items()}


def evidence_for(fid: str, evidence: dict[str, str]) -> str:
    """Look up an id's section evidence under pytest's section-naming forms.

    A section header names a class-based test as ``TestClass.test_method`` and a
    module-level test as ``test_method``, while the failing id carries the whole
    node path. Match on the class-and-method suffix first, then on the method.
    """
    parts = fid.split("::")
    keys = [".".join(parts[1:]), parts[-1]] if len(parts) > 1 else [fid]
    for key in keys:
        if key in evidence:
            return evidence[key].strip()
    return ""


def _pick(body: list[str]) -> str:
    for ln in body:
        if "Read-only file system" in ln and ln.lstrip().startswith("E "):
            return ln.strip()[2:]
    for ln in body:
        if "Read-only file system" in ln:
            return ln.strip().split(": in ", 1)[-1]
    for ln in reversed(body):
        if ln.lstrip().startswith("E "):
            return ln.strip()[2:]
    return ""


def main(docs_root: pathlib.Path, draw: bool = False, check: bool = False) -> int:
    global FRAG, FIG_DIR, RECORD
    FRAG = docs_root / "evidence/fragments/the-shared-suite-failures-are-explained"
    FIG_DIR = (
        docs_root
        / "figures/the-shared-suite-failures-are-explained"
        / "the-shared-suite-failures-are-explained-s1"
    )
    RECORD = (
        docs_root / "evidence/fragments/names-follow-the-rules/catalog-reading.json"
    )

    recorded = json.loads(RECORD.read_text())["suite"]["head"]
    rec_ids = [i for i in recorded["failure_ids"] if i]

    base, classified = classify.load_arms("f-")
    arms = {}
    for log_name, key, factor, fence, note in ARMS_META:
        path = arm_log(log_name)
        arm = classified[key] if key in classified else classify.read_arm(path)
        arms[key] = arm | {
            "log": f"arms/{path.name}",
            "factor": factor,
            "fence": fence,
            "note": note,
            "log_name": log_name,
        }

    base_ids = set(base["ids"])
    rec_set = set(rec_ids)
    classified_ids = classify.classify_ids(base, classified)

    evidence = section_evidence(base["lines"])
    attribution = []
    for fid in sorted(base_ids):
        entry = classified_ids[fid]
        attribution.append(
            {
                "id": fid,
                "class": entry["class"],
                "cause": entry["cause"],
                "mechanism": entry["mechanism"],
                "showing_arm": entry["arm"],
                "also_cleared_by": sorted(entry["clears_in"]),
                "evidence": evidence_for(fid, evidence),
            }
        )

    attribution.sort(key=lambda a: a["id"])
    unexplained = classify.unexplained_ids(classified_ids)
    classes = {}
    for a in attribution:
        classes[a["class"]] = classes.get(a["class"], 0) + 1

    # Counts the prose quotes, read from the base arm's own log rather than
    # stated: pytest emits one failure section per failing test with a
    # traceback, and a parameterised id can fail without one.
    bodies = section_bodies(base["lines"])
    prose = {
        "failure_sections": len(bodies),
        "signature_sections": sum(
            1
            for body in bodies.values()
            if any("Read-only file system" in ln for ln in body)
        ),
        "parameterised_without_section": len(base_ids) - len(bodies),
    }
    prose["downstream_sections"] = (
        prose["failure_sections"] - prose["signature_sections"]
    )

    collect_main = (LOG_DIR / "collect-main.tail").read_text(errors="replace")
    collect_errors = sorted(set(re.findall(r"^ERROR (\S+)", collect_main, flags=re.M)))

    result = {
        "node": "the-shared-suite-failures-are-explained-s1",
        "recorded": {
            "revision": recorded["revision"],
            "command": recorded["command"],
            "failure_count": recorded["failure_count"],
            "source": "docs/evidence/fragments/names-follow-the-rules/catalog-reading.json",
        },
        "base_arm": {
            "revision": arms["base"]["header"].get("revision"),
            "command": arms["base"]["header"].get("command"),
            "host": arms["base"]["header"].get("host"),
            "summary": arms["base"]["summary"],
            "exit": arms["base"]["exit"],
            "failure_count": len(base_ids),
            "log": arms["base"]["log"],
        },
        "prose_counts": prose,
        "arms": {
            k: {
                kk: vv
                for kk, vv in v.items()
                if kk not in {"lines", "header", "ids", "reported"}
            }
            | {
                "revision": v["header"].get("revision"),
                "host": v["header"].get("host"),
                "failure_count": len(v["reported"]),
            }
            for k, v in arms.items()
        },
        "reconciliation": {
            "overlap": sorted(base_ids & rec_set),
            "overlap_count": len(base_ids & rec_set),
            "only_in_base": sorted(base_ids - rec_set),
            "only_in_recorded": sorted(rec_set - base_ids),
        },
        "class_counts": classes,
        "unexplained": unexplained,
        "attribution": attribution,
        "residual_observations": {
            "home_rw_arm": {
                "failure_count": len(arms["home-rw"]["reported"]),
                "not_in_reproduced_set": sorted(set(arms["home-rw"]["ids"]) - base_ids),
                "note": (
                    "The arm that makes $HOME writable also substitutes an empty home. "
                    f"Its {len(arms['home-rw']['reported'])} failing lines name a missing "
                    "catalog checkout configuration ('no catalog checkout is resolved, so "
                    "the reviewing guide has no reviewable address'); none of their ids is "
                    f"in the reproduced {len(base_ids)}, and none fails in the base arm."
                ),
            },
            "open_arm": {
                "failure_count": len(arms["open"]["reported"]),
                "not_in_reproduced_set": sorted(set(arms["open"]["ids"]) - base_ids),
            },
            "tmp_rw_arm": {
                "extra_over_base": sorted(set(arms["tmp-rw"]["ids"]) - base_ids),
                "note": (
                    "One extra id fails only in the arms whose /tmp is writable. Its "
                    "assertion is report.errors == [], and the error it reports is "
                    "'ISNC working tree has uncommitted changes first' — a state "
                    "artefact of the sibling ISN checkout at the moment of that arm. "
                    "It is not one of the recorded 99."
                ),
            },
        },
        "environment": {
            "question": (
                "does the shared environment collect the default tier cleanly from the "
                "main checkout and from a worktree?"
            ),
            "main_checkout": {
                "result": "EXIT=2",
                "collected": "17899/19055",
                "log": "arms/collect-main.tail",
            },
            "worktree": {
                "result": "EXIT=2",
                "collected": "17899/19055",
                "log": "arms/collect-worktree.tail",
            },
            "identical_failure": True,
            "cause": (
                "The shared environment's editable imas-standard-names install is at main "
                "2a30e11, whose physics-domain vocabulary was refactored to name-only "
                "physics (plasma_state); this tree's domains.yaml still pins the retired "
                "names (core_plasma_physics, plasma_measurement_diagnostics, "
                "computational_workflow). iter_codex.definitions.physics refuses the "
                "mismatch at import, so 19 modules fail to collect identically from both "
                "trees. The skew is the environment, not the tree."
            ),
            "action": "not changed; the line stops here.",
            "collection_error_modules": collect_errors,
        },
    }

    payload = {
        "attribution.json": json.dumps(result, indent=2) + "\n",
        "attribution.html": render_html(result),
    }

    if check:
        with tempfile.TemporaryDirectory(prefix="emit-evidence-") as tmp:
            tmpdir = pathlib.Path(tmp)
            ok = True
            for name, text in payload.items():
                (tmpdir / name).write_text(text)
                committed = FRAG / name
                if not committed.exists():
                    print(f"{name}: no committed file to compare with")
                    ok = False
                    continue
                same = committed.read_bytes() == text.encode()
                print(
                    f"{name}: {'matches' if same else 'DIFFERS from'} the committed file"
                )
                ok = ok and same
        print(
            f"check: {'passed' if ok else 'FAILED'} ({len(payload)} files); wrote nothing"
        )
        return 0 if ok else 1

    FRAG.mkdir(parents=True, exist_ok=True)
    (FRAG / "arms").mkdir(exist_ok=True)
    if LOG_DIR != ARMS:
        for name in (
            "f-base",
            "f-home-rw",
            "f-tmp-rw",
            "f-archive",
            "f-open",
            "f-logdir",
        ):
            shutil.copy2(arm_log(name), FRAG / "arms" / f"{name}.log")
        shutil.copy2(arm_log("isn-current"), FRAG / "arms" / "isn-current.log")
        for name in ("base", "home-rw", "tmp-rw", "archive", "open"):
            shutil.copy2(
                LOG_DIR / f"{name}.log", FRAG / "arms" / f"calibration-{name}.log"
            )
        shutil.copy2(
            ARMS / "classification.json",
            FRAG / "arms" / "calibration-classification.json",
        )
        shutil.copy2(LOG_DIR / "collect-main.tail", FRAG / "arms" / "collect-main.tail")
        shutil.copy2(
            LOG_DIR / "collect-worktree.tail", FRAG / "arms" / "collect-worktree.tail"
        )
        shutil.copy2(ARMS / "run_arm.sh", FRAG / "arms" / "run_arm.sh")
        shutil.copy2(ARMS / "classify.py", FRAG / "arms" / "classify.py")

    for name, text in payload.items():
        (FRAG / name).write_text(text)
    if draw:
        draw_figure(result)
    print(f"arms := {ARMS}")
    print(f"logs := {LOG_DIR}")
    print(f"record := {RECORD}")
    print(
        f"wrote {FRAG / 'attribution.html'} and .json; classes={classes}; unexplained={len(unexplained)}"
    )
    return 0


def esc(text: str) -> str:
    return html.escape(text, quote=False)


def render_html(res: dict) -> str:
    b = res["base_arm"]
    rows = []
    for key, meta in [
        ("base", "none (fenced base)"),
        ("tmp-rw", "<code>/tmp</code> writable"),
        ("archive", "<code>git archive</code> tree"),
        ("home-rw", "<code>$HOME</code> writable (empty home)"),
        ("logdir", "CLI log directory writable"),
        ("open", "no fence"),
        ("isn-current", "installed ISN vocabulary"),
    ]:
        a = res["arms"][key]
        count = (
            a.get("failure_count", "not collected")
            if key != "isn-current"
            else "not collected"
        )
        rows.append(
            f'<tr id="attr-arm-{key}"><td><code>{key}</code></td><td>{meta}</td>'
            f"<td>{esc(str(count))}</td><td>{esc(a['summary'] or 'collection aborted')}</td>"
            f"<td><code>{esc(a['exit'] or '')}</code></td>"
            f'<td><a href="{esc(a["log"])}"><code>{esc(a["log"].split("/")[-1])}</code></a></td></tr>'
        )
    attribution_rows = "\n".join(
        '<tr id="attr-id-{slug}"><td><code>{fid}</code></td><td>{cls}</td>'
        "<td>{cause}</td><td><code>{arm}</code></td><td>{ev}</td></tr>".format(
            slug=re.sub(r"[^A-Za-z0-9]+", "-", a["id"]).strip("-"),
            fid=esc(a["id"]),
            cls=esc(a["class"]),
            cause=esc(a["cause"]),
            arm=esc(a["showing_arm"] or "—"),
            ev=f"<code>{esc(a['evidence'])}</code>" if a["showing_arm"] else "",
        )
        for a in res["attribution"]
    )
    rec = res["reconciliation"]
    env = res["environment"]
    residual = res["residual_observations"]
    class_line = ", ".join(f"{k}: {v}" for k, v in sorted(res["class_counts"].items()))
    errs = "\n".join(
        f"<li><code>{esc(m)}</code></li>" for m in env["collection_error_modules"]
    )
    prose = res["prose_counts"]
    unsectioned = (
        f"The {prose['parameterised_without_section']} ids without a traceback section clear in "
        "the same arm."
        if prose["parameterised_without_section"]
        else "Every id has a traceback section in that log."
    )

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>attribution: every one of the recorded failing ids has a measured cause</title>
</head>
<body>
<section id="the-shared-suite-failures-are-explained-attribution">
<h1>attribution: every one of the recorded failing ids has a measured cause</h1>

<p>A base arm at current <code>main</code> (<code>{esc(b["revision"])}</code>) reproduces the
recorded {res["recorded"]["failure_count"]} failing ids exactly: <strong>{rec["overlap_count"]} of
{res["recorded"]["failure_count"]} in common, {len(rec["only_in_base"])} ids only in the base arm,
{len(rec["only_in_recorded"])} ids only in the recorded set.</strong> Each id is assigned the
single-factor arm in which it passes while the base arm fails it, in the order
<code>classify.py</code> tests the factors; no arm is assumed. Classes assigned:
{class_line}. <strong>{len(res["unexplained"])} ids remain unexplained.</strong></p>

<p>The sharpest arm changes the writability of one path: the real home stays read-only, with its
contents unchanged, and only <code>~/.local/share/iter-codex/logs</code> is mounted writable. That
arm <strong>passes the whole suite</strong> —
<code>{esc(res["arms"]["logdir"]["summary"] or "")}</code>, <code>{esc(res["arms"]["logdir"]["exit"])}</code>
— so every one of the {res["recorded"]["failure_count"]} ids clears there.</p>

<p>The mechanism is the CLI's own log directory. <code>iter_codex.cli.logging.get_log_dir()</code>
resolves <code>$HOME/.local/share/iter-codex/logs</code> and calls
<code>mkdir(parents=True, exist_ok=True)</code> whenever a command runs. With <code>/home</code>
mounted read-only the call raises <code>OSError(30, 'Read-only file system')</code>, which
<code>CliRunner</code> reports as exit code 1 before the command body runs; the tests then see an
empty output and an uncalled mock. Of the {prose["failure_sections"]} failure sections pytest
emitted in the base arm, {prose["signature_sections"]} carry the read-only-file-system signature
directly and the other {prose["downstream_sections"]} are its downstream assertions (an unpack of
a <code>call_args</code> that is <code>None</code>, an audit that was called zero times, and a
report file the command never reached). {unsectioned} That the whole suite passes with the log
directory writable is what makes the assignment a measurement rather than a reading of the
traceback: one path changed, every id clears.</p>

<figure>
<img style="width:100%" src="/imas-codex/figures/the-shared-suite-failures-are-explained/the-shared-suite-failures-are-explained-s1/{FIG_NAME}"
 alt="failing ids by arm: base (fenced) has {res["arms"]["base"]["failure_count"]}, /tmp writable {res["arms"]["tmp-rw"]["failure_count"]} and git-archive tree {res["arms"]["archive"]["failure_count"]}; log dir writable drops to {res["arms"]["logdir"]["failure_count"]} and home writable to {res["arms"]["home-rw"]["failure_count"]} of its own artefacts">
<figcaption>Failing ids per arm of <code>tests/standard_names/</code>, served from the
evidence fragment's logs. <code>log dir writable</code> and <code>home writable</code>
are drawn in the highlight colour; every other arm is the population. An arm's
height is its whole failure count, including failures that are not in the recorded
set — that is why <code>home writable</code> and <code>no fence</code> do not read
zero. <code>log dir writable</code> carries the result, so its zero is marked with a
point at the axis: a zero-length bar cannot carry the highlight colour.</figcaption>
</figure>

<h2 id="attr-setting">The arms and their one factor</h2>

<p>Every arm is its own job on <code>all_debug</code>, reconstructs the fenced worker's gate
conditions (a private mount namespace, a read-only tmpfs <code>/tmp</code> with a writable nested
scratch, and the inherited read-only <code>/home</code>), and differs from the base arm in exactly
one factor. All arms hold the installed <code>imas-standard-names</code> package at the
pre-refactor revision (<code>7eaf707^</code>, extracted read-only from that repository's history)
because the shared environment's current install cannot import this tree at all — see
<a href="#attr-environment">the environment measurement</a>.</p>

<table id="attr-arms">
<caption>Each log's last line is its own bare <code>EXIT=</code> line.</caption>
<thead><tr><th>arm</th><th>factor changed from base</th><th>failing ids</th><th>summary</th><th>exit</th><th>log</th></tr></thead>
<tbody>
{"".join(rows)}
</tbody>
</table>

<h2 id="attr-reconciliation">Reconciliation with the recorded set</h2>

<p>The recorded set is the <code>suite.head</code> block of
<code>docs/evidence/fragments/names-follow-the-rules/catalog-reading.json</code> at
<code>{esc(res["recorded"]["revision"])}</code>: {res["recorded"]["failure_count"]} ids, exit 1,
completed. The base arm at <code>{esc(b["revision"])}</code> reports
<code>{esc(b["summary"] or "")}</code> with <code>{esc(b["exit"])}</code> on
<code>{esc(b["host"] or "")}</code>.</p>

<p><strong>Only in the base arm: {len(rec["only_in_base"])}.</strong> The base arm is run with the
faithful pre-refactor ISN package, and its failing set is identical to the recorded one; the earlier
mixed shadow (current package code, pre-refactor vocabulary file only) added nine ids, all of them
vocabulary-reconciliation assertions, and they are recorded in the run directory's
<code>arms/classification.json</code> rather than here.</p>

<p><strong>Only in the recorded set: {len(rec["only_in_recorded"])}.</strong> No recorded id fails
to reproduce.</p>

<p>A calibration family of arms (<code>arms/calibration-*.log</code>,
<code>arms/calibration-classification.json</code>) was run first with a mixed shadow — the current
package's code with only its vocabulary file reverted. It reproduced the same 99 ids and added nine
vocabulary-reconciliation ids (<code>test_declared_order_covers_vocabulary</code>,
<code>test_export_catalog_files.py</code>, <code>test_catalog_layout_hierarchy.py</code>,
<code>test_compose_prompt_examples_round_trip.py</code>, <code>test_export_determinism.py</code>).
Those nine are the shadow's own inconsistency, not the tree's, and they disappear when the whole
pre-refactor package is held instead. The family is kept because it is the measurement that
identified the skew; the attribution above uses only the faithful family.</p>

<h2 id="attr-ids">Every id, with its cause and the arm that shows it</h2>

<table id="attr-idtable">
<thead><tr><th>id</th><th>class</th><th>cause</th><th>arm where the id passes</th><th>base-arm evidence</th></tr></thead>
<tbody>
{attribution_rows}
</tbody>
</table>

<h2 id="attr-unexplained">Unexplained ids</h2>
<p>{"None. Every reproduced id clears in an arm that changes one factor." if not res["unexplained"] else ", ".join(f"<code>{esc(i)}</code>" for i in res["unexplained"])}</p>

<h2 id="attr-residuals">Failures the arms show that are not in the recorded set</h2>

<p><strong>The <code>home-rw</code> arm reports {residual["home_rw_arm"]["failure_count"]}
failures, of which {len(residual["home_rw_arm"]["not_in_reproduced_set"])} are not in the reproduced
set.</strong> Making <code>$HOME</code> writable also replaces its contents with an empty directory,
and those failures name the configuration that substitution removes: <em>“no catalog checkout
resolved, so the reviewing guide has no reviewable address”</em>. They are the arm's own artefact,
they do not fail in the base arm, and none is in the recorded set. The <code>open</code> arm shows
the same set plus the one transient id below.</p>

<p><strong>One extra id fails only in the arms whose <code>/tmp</code> is writable</strong>:
<code>tests/standard_names/test_export_sidecar_surface.py::TestPublishGateMovesWithTheShape::test_the_current_shape_stamp_passes_the_gate</code>.
Its assertion is <code>report.errors == []</code>, and the error it reports is “ISNC working tree
has uncommitted changes first” — the sibling grammar checkout was dirty during that arm. It is a
state artefact of a peer checkout, transient, and not one of the {res["recorded"]["failure_count"]}.</p>

<h2 id="attr-environment">Does the shared environment collect the default tier cleanly?</h2>

<p><strong>No — identically from the main checkout and from a worktree.</strong>
<code>pytest --collect-only</code> on the default markers aborts in both with
<strong>EXIT=2, 17899 of 19055 tests collected, and the same 19 collection errors</strong>
(<code>arms/collect-main.tail</code>, <code>arms/collect-worktree.tail</code>). Two trees producing
the same 19 errors rules the trees out and the shared environment in.</p>

<p>The shared environment's editable <code>imas-standard-names</code> install is at main
<code>2a30e11</code>. Its physics-domain vocabulary was refactored to name only physics
(<code>plasma_state</code>); this tree's <code>domains.yaml</code> still pins the retired names
(<code>core_plasma_physics</code>, <code>plasma_measurement_diagnostics</code>,
<code>computational_workflow</code>). <code>iter_codex.definitions.physics</code> refuses the
mismatch at import time, before any test runs:</p>
<ul>
{errs}
</ul>
<p>The environment was not synced and the line stops here. Every arm above therefore measures the
tree, not the skew: the pre-refactor package is held at <code>7eaf707^</code> on
<code>PYTHONPATH</code>, shadowing the installed copy without writing to that repository. The
probe that measures the skew itself is <code>arms/isn-current.log</code>: it collects nothing and
exits 2.</p>

<h2 id="attr-reproduce">Reproduction</h2>
<p><code>arms/emit_evidence.py</code> regenerates <code>attribution.html</code> and
<code>attribution.json</code> from the committed logs beside it, and rewrites both byte for byte
when the logs are unchanged. <code>arms/classify.py</code> owns the reading and the classification:
<code>emit_evidence.py</code> imports it and derives each id's class, cause and showing arm from the
single-factor arm in which that id passes while the base arm fails it, so nothing about an id is
stated and an id no arm clears would be reported unexplained. Each arm is <code>bash
arms/run_arm.sh &lt;arm&gt; &lt;checkout|archive&gt; &lt;tmp:ro|rw&gt; &lt;home:ro|rw|logdir&gt;
faithful</code> inside its own <code>all_debug</code> job, and <code>arms/classify.py f-</code>
recomputes the same attribution from the logs. <code>--check</code> rebuilds both files in a
temporary directory, compares them with the committed ones without writing, and exits non-zero on
any difference, so a hand edit to either file is caught;
<code>arms/emit-evidence-check.txt</code> records its run. The full run directory holds the scratch
trees, the pre-refactor package and every arm's unfiltered log.</p>
</section>
</body>
</html>
"""


def draw_figure(res: dict) -> None:
    """Redraw the failing-ids figure through the repository's checked export."""
    # locate the repository from this file, not from --docs-root, which may
    # point at a scratch tree for a comparison run
    repo_root = find_docs_root(ARMS).parent
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    import matplotlib

    matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    from iter_codex.plotting.style import (
        REFERENCE,
        STYLE,
        SUBJECT,
        save_figure,
        use_style,
    )

    use_style(**STYLE)
    order = ["base", "tmp-rw", "archive", "home-rw", "logdir", "open"]
    labels = {
        "base": "base (fenced)",
        "tmp-rw": "/tmp writable",
        "archive": "git-archive tree",
        "home-rw": "home writable",
        "logdir": "log dir writable",
        "open": "no fence",
    }
    counts = [res["arms"][k]["failure_count"] for k in order]
    highlight = {"logdir", "home-rw"}

    fig, ax = plt.subplots(figsize=(14, 7.2))
    pos = list(range(len(order)))[::-1]
    colours = [SUBJECT if k in highlight else REFERENCE for k in order]
    ax.barh(pos, counts, height=0.6, color=colours, zorder=2)
    for y, k, c in zip(pos, order, counts, strict=True):
        ax.text(
            c + 1.5, y, str(c), va="center", ha="left", fontsize=14, color="#333333"
        )
        if k in highlight and c == 0:
            # a zero-length bar cannot carry the highlight colour, so the arm
            # that carries the result is marked at the axis instead
            ax.plot(
                [0],
                [y],
                marker="o",
                markersize=9,
                color=SUBJECT,
                clip_on=False,
                zorder=3,
            )
    ax.set_yticks(pos)
    ax.set_yticklabels([labels[k] for k in order])
    ax.set_xlabel("failing ids")
    ax.set_xticks(range(0, max(counts) + 1, 20))
    ax.set_xlim(0, max(counts) * 1.12)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="both", length=0)
    fig.subplots_adjust(left=0.18, right=0.96, top=0.92, bottom=0.14)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    receipt = save_figure(fig, FIG_DIR / FIG_NAME)
    plt.close(fig)
    print(
        f"figure -> {receipt['path']} ({receipt['bytes']} bytes, "
        f"{receipt['declared_cm'][0]:g}x{receipt['declared_cm'][1]:g} cm)"
    )


def _cli() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--docs-root",
        type=pathlib.Path,
        default=None,
        help="the repository's docs directory (default: located from this file)",
    )
    parser.add_argument(
        "--figure",
        action="store_true",
        help="also redraw the failing-ids SVG (depends on the matplotlib version)",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="compare regenerated files with the committed ones; write nothing",
    )
    args = parser.parse_args()
    docs_root = args.docs_root or find_docs_root(ARMS)
    if docs_root is None:
        parser.error("no docs/evidence/fragments above this file; pass --docs-root")
    return main(docs_root, draw=args.figure, check=args.check)


if __name__ == "__main__":
    raise SystemExit(_cli())
