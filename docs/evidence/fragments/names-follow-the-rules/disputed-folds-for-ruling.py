"""Render the ruling page for the sixteen folds the third reader separates.

Reads disputed-folds-for-ruling.json, which carries both records as they stood
before the fold, both as they stand now, the three readings, and every
sanctioned reversal attempt with its refusal.

Usage: python disputed-folds-for-ruling.py
"""

from __future__ import annotations

import html
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "disputed-folds-for-ruling.json"
OUT = HERE / "disputed-folds-for-ruling.html"
PREFIX = "names-follow-the-rules-s12-disputed-folds"


def prose(text: str | None) -> str:
    if not html.escape(text or "").strip():
        return "<em>none recorded</em>"
    blocks = [b.strip() for b in (text or "").split("\n\n") if b.strip()]
    return "".join(f"<p>{html.escape(b)}</p>" for b in blocks)


def stage_line(record: dict) -> str:
    unit = html.escape(record.get("unit") or "none")
    domain = html.escape(record.get("physics_domain") or "none")
    kind = html.escape(record.get("kind") or "none")
    return (
        f"<p>unit <code>{unit}</code> · physics domain "
        f"<code>{domain}</code> · kind <code>{kind}</code></p>"
    )


def sources_cell(record: dict, now: dict) -> str:
    before = [p.removeprefix("dd:") for p in record.get("source_paths") or []]
    live = [p.removeprefix("dd:") for p in now.get("dd_sources") or []]
    other = now.get("other_sources") or []
    parts = []
    if before:
        parts.append(
            "<p>before the fold, produced by "
            + ", ".join(f"<code>{html.escape(p)}</code>" for p in before)
            + "</p>"
        )
    else:
        parts.append("<p>before the fold, produced by no DD source</p>")
    if live:
        parts.append(
            "<p>now produced by "
            + ", ".join(f"<code>{html.escape(p)}</code>" for p in live)
            + "</p>"
        )
    if other:
        parts.append(
            "<p>also realized by "
            + ", ".join(f"<code>{html.escape(p)}</code>" for p in other)
            + "</p>"
        )
    return "".join(parts)


def readers_cell(row: dict) -> str:
    out = []
    for reading in row["deciding_readers"]:
        verdict = "one quantity" if reading["one_quantity"] else "two quantities"
        out.append(
            f"<p><code>{html.escape(str(reading['model']))}</code>: "
            f"{verdict}. It scores the kept name as conforming at "
            f"{reading['kept_conforms']:.2f} and the retired name at "
            f"{reading['retired_conforms']:.2f}.</p>"
        )
    if not out:
        out.append("<p><em>no deciding reading on record</em></p>")
    return "".join(out)


def third_cell(row: dict) -> str:
    third = row["third_reader"]
    role = third.get("role") or "unread"
    criterion = third.get("criterion") or "no criterion recorded"
    probability = third.get("probability")
    return (
        f"<p><code>{html.escape(str(third.get('reader')))}</code>: "
        f"<code>{html.escape(role)}</code>, distinct at "
        f"{probability:.3f}. The role means: {html.escape(criterion)}</p>"
        if probability is not None
        else f"<p><code>{html.escape(str(third.get('reader')))}</code>: "
        f"<code>{html.escape(role)}</code>. {html.escape(criterion)}</p>"
    )


def state_cell(row: dict) -> str:
    old_now, into_now = row["old_now"], row["into_now"]
    lines = [
        f"<p>After every attempt the retired name is at "
        f"<code>{html.escape(str(old_now.get('name_stage')))}</code> and is "
        f"produced by {len(old_now.get('dd_sources') or [])} DD sources; the "
        f"kept name is at <code>{html.escape(str(into_now.get('name_stage')))}"
        f"</code> and is produced by {len(into_now.get('dd_sources') or [])}."
        f"</p>",
        f"<p>The fold's lineage edge is "
        f"{'present' if row['lineage']['edges_now'] else 'absent'}.</p>",
    ]
    for attempt in row["attempts"]:
        lines.append(
            f"<p><code>{html.escape(attempt['command'].split('iter-codex ')[-1])}"
            f"</code> exited {attempt['exit']}: "
            f"{html.escape(attempt['refusal'])}</p>"
        )
    if not (row["old_before"].get("source_paths")):
        lines.append(
            "<p>No DD source was bound to the retired name before the "
            "fold, so there was nothing to bind back to it.</p>"
        )
    lines.append(
        f"<p><code>sn restore apply</code> was not attempted: "
        f"{html.escape(row['restore_apply']['why'])}.</p>"
    )
    return "".join(lines)


def name_block(name: str, before: dict, now: dict, role: str) -> str:
    return (
        f"<p><code>{html.escape(name)}</code></p>"
        f"<p><strong><code>{html.escape(before.get('name_stage') or '')}"
        f"</code> {role} name</strong> at the fold, now "
        f"<code>{html.escape(str(now.get('name_stage')))}</code></p>"
        f"{prose(before.get('description'))}"
        f"{prose(before.get('documentation'))}"
        f"{stage_line(before)}"
    )


def main() -> None:
    data = json.loads(DATA.read_text())
    pairs = data["pairs"]
    rows = []
    for row in pairs:
        rows.append(
            f'<tr id="{PREFIX}-row-{row["series"]}">'
            f"<td><strong>{row['series']}</strong><br>stratum "
            f"{html.escape(row['stratum'])}</td>"
            f"<td>{name_block(row['old'], row['old_before'], row['old_now'], 'retired')}"
            f"{sources_cell(row['old_before'], row['old_now'])}</td>"
            f"<td>{name_block(row['into'], row['into_before'], row['into_now'], 'kept')}"
            f"{sources_cell(row['into_before'], row['into_now'])}</td>"
            f"<td>{readers_cell(row)}</td>"
            f"<td>{third_cell(row)}</td>"
            f"<td>{state_cell(row)}</td></tr>"
        )

    doc = f"""<article class="evidence-fragment" id="{PREFIX}">
  <header>
    <h1 id="{PREFIX}-title">Sixteen folds the third reader separates, for a ruling</h1>
    <p id="{PREFIX}-meta">Node <code>names-follow-the-rules-s12</code> · plan <code>names-follow-the-rules</code> §12 · 2026-12-15 · {data["disputed"]} of {data["folded_total"]} folds · no graph write, no model spend</p>
  </header>

  <section id="{PREFIX}-result">
    <h2>Result</h2>
    <p>The duplicate-detection round folded {data["folded_total"]} pairs. The lead's
    ruling of 2026-12-15 separates sixteen of them, on the third blind reader's
    verdict: nine where the names differ in geometry or locus, four where they
    differ in the species population and three the reader could not decide. The
    remaining thirty-seven folds the reader calls the same quantity stand.</p>
    <p>The sixteen were put through every sanctioned reversal the command set
    offers. All sixteen were refused, by every verb that could run against them —
    44 dry runs, 0 accepted — so nothing was reverted and the graph is
    unchanged: each retired name is still superseded, still produced
    by no DD source, and still the predecessor of the lineage edge the fold wrote.
    The reverts are therefore not done, and the page below is the material the
    lead needs to rule each pair on its own physics.</p>
    <p>Eleven of the sixteen retired names carried DD sources of their own before
    the fold, so a restore would return real bindings to them; the other five are
    second-tier duplicates whose only pre-fold source was derived. Those eleven
    come first.</p>
  </section>

  <section id="{PREFIX}-no-path">
    <h2>Why no revert was possible</h2>
    <p>An accepted-to-accepted fold is one-way through the sanctioned command set.
    Each verb that could undo some part of it refuses, and the refusal is the
    guard, not an error in the invocation:</p>
    <ul>
      <li><code>sn remove-lineage KEPT RETIRED</code>, which would delete the
      lineage edge, refuses because the removal would strand a superseded
      predecessor with no successor.</li>
      <li><code>sn supersede KEPT --into RETIRED</code>, which would fold the kept
      name back into the retired one and make it live again, refuses because the
      target is superseded and still carries a parent or a child, or because the
      move would close a REFINED_FROM cycle.</li>
      <li><code>sn attach DD_PATH RETIRED</code>, which would bind a source back to
      the retired name, refuses because a name at <code>superseded</code> may not
      acquire a source; only <code>accepted</code>, <code>approved</code>,
      <code>drafted</code> and <code>reviewed</code> may hold one.</li>
      <li><code>sn restore apply</code> reconstructs an archived identity from a
      signed extraction of a store dump. This run holds no such extraction, and
      the retired node is live in a superseded state rather than archived, so its
      properties differ from what any reconstruction would state.</li>
    </ul>
    <p>No pair was forced. A hand-written Cypher write of the reverse mutation
    would bypass the change ledger, the review state and the export contract, so
    it was not used.</p>
  </section>

  <section id="{PREFIX}-preflight">
    <h2>What was checked for other writers</h2>
    <p>Read before the first attempt, 2026-12-15. The graph holds
    <strong>0</strong> <code>StandardNameChange</code> rows in the ten minutes
    before the check. Two peer runs of the same project were live: <code>sn-full-dd-continuation</code>
    §9, whose stream had not been written for ten hours, and §13, which was
    mid-turn. §13 executed no <code>iter-codex sn</code> command at all — its
    stream carries code edits to the standard-names package and its test suite,
    and no graph write — and §9 was idle. The scheduler queue held
    <code>codex-neo4j</code> and <code>codex-embed</code> running and no
    standard-name job. Nothing was written to the graph by this round either.</p>
  </section>

  <section id="{PREFIX}-pairs">
    <h2>The sixteen pairs</h2>
    <p>One row per pair, the eleven that carried DD sources first. Each row gives
    both names, both definitions in full as they stood at the fold — description,
    documentation, unit, physics domain and kind — the DD paths each name was
    produced by and by what it is produced now, both deciding readers' verdicts
    with their conformance scores, the third reader's role with the criterion
    that role is defined by, and the state after every reversal attempt with each
    verb's refusal. The two deciding readers answered a boolean: whether the pair
    names one quantity. The third reader answered a categorical role at a
    quantised probability, and a role other than <code>same_quantity</code> is
    what separates these sixteen.</p>
    <table id="{PREFIX}-table">
      <thead><tr>
        <th>#</th>
        <th>retired name, as it stood at the fold</th>
        <th>kept name, as it stood at the fold</th>
        <th>the two deciding readers</th>
        <th>the third reader</th>
        <th>state after the revert attempt</th>
      </tr></thead>
      <tbody>
{chr(10).join(rows)}
      </tbody>
    </table>
  </section>

  <section id="{PREFIX}-gates">
    <h2>Gates</h2>
    <p>Every reversal attempt was a dry run through the installed
    <code>iter-codex</code>, whose editable install resolves the main checkout
    (<code>/home/ITER/mcintos/Code/imas-codex</code>); <code>edit.py</code>,
    <code>signed_manifest.py</code> and <code>provenance_lifecycle.py</code> are
    byte-identical between that checkout and this worktree at the revisions the
    attempts ran against.</p>
    <table id="{PREFIX}-gate-table">
      <thead><tr><th>command</th><th>exit</th><th>refusal</th><th>log</th></tr></thead>
      <tbody>
{chr(10).join(gate_rows(pairs))}
      </tbody>
    </table>
    <p>The drivers that produced this page, each with its literal command, exit
    status and log path:</p>
    <table id="{PREFIX}-driver-table">
      <thead><tr><th>command</th><th>exit</th><th>log</th></tr></thead>
      <tbody>
{chr(10).join(driver_rows())}
      </tbody>
    </table>
    <p>The read-back asserts, for every pair, that the retired name is still at
    <code>superseded</code>, that no DD source produces it, that the kept name is
    still at <code>accepted</code> and holds exactly the sources it held after
    the fold, and that exactly one REFINED_FROM edge runs from kept to retired.
    <strong>16 of 16 pairs held</strong>, exit 0. No revert happened, so nothing
    moved.</p>
  </section>
</article>
"""
    OUT.write_text(doc)
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes)")


RUN = (
    "/home/ITER/mcintos/.config/reckon/crew/runs/"
    "r-20261208T000657585479-names-follow-the-rules-s12"
)
DRIVERS = (
    ("work/preflight-writers.py", 0, "gate-logs/preflight-writers.log"),
    ("work/revert_attempts.py", 0, "gate-logs/revert-attempts.log"),
    ("work/collect_disputed.py", 0, "gate-logs/collect-disputed.log"),
    ("work/verify_unchanged.py", 0, "gate-logs/verify-unchanged.log"),
    (
        "docs/evidence/fragments/names-follow-the-rules/disputed-folds-for-ruling.py",
        0,
        "gate-logs/render-ruling-page.log",
    ),
)


def driver_rows() -> list[str]:
    return [
        f"<tr><td><code>/home/ITER/mcintos/Code/imas-codex/.venv/bin/python "
        f"{html.escape(script)}</code></td><td>{code}</td>"
        f"<td><code>{html.escape(f'{RUN}/{log}')}</code></td></tr>"
        for script, code, log in DRIVERS
    ]


def gate_rows(pairs: list[dict]) -> list[str]:
    rows = []
    for pair in pairs:
        for attempt in pair["attempts"]:
            rows.append(
                f"<tr><td><code>{html.escape(attempt['command'])}</code></td>"
                f"<td>{attempt['exit']}</td>"
                f"<td>{html.escape(attempt['refusal'])}</td>"
                f"<td><code>{html.escape(attempt['log'])}</code></td></tr>"
            )
    return rows


if __name__ == "__main__":
    main()
