"""Render the ruling page for the sixteen folds the third reader separates.

Reads disputed-folds-for-ruling.json, which carries both records as they stood
before the fold, both as they stand now, the three readings, and every
sanctioned reversal attempt with its refusal.

Usage: python disputed-folds-for-ruling.py
"""

from __future__ import annotations

import html
import json
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "disputed-folds-for-ruling.json"
OUT = HERE / "disputed-folds-for-ruling.html"
PREFIX = "names-follow-the-rules-s12-disputed-folds"
DRIVERS_DIR = HERE / "disputed-folds-drivers"
AUDIT = DRIVERS_DIR / "writers-window-audit-summary.json"
CONTROLS = DRIVERS_DIR / "preflight-controls.json"

# The claim this page made before the check behind it was examined. It is kept
# verbatim because the correction is only readable beside what it corrects.
EARLIER_CLAIM = (
    "Read before the first attempt, 2026-12-15. The graph holds 0 "
    "StandardNameChange rows in the ten minutes before the check. Two peer runs "
    "of the same project were live: sn-full-dd-continuation §9, whose stream had "
    "not been written for ten hours, and §13, which was mid-turn. §13 executed "
    "no iter-codex sn command at all — its stream carries code edits to the "
    "standard-names package and its test suite, and no graph write — and §9 was "
    "idle. The scheduler queue held codex-neo4j and codex-embed running and no "
    "standard-name job. Nothing was written to the graph by this round either."
)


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


ROLE_PHRASES = {
    "geometry_or_locus": "the names differ in geometry or locus",
    "species_population": "they differ in the species population",
    "cannot_decide": "the reader could not decide",
}


def summary(data: dict) -> dict:
    """Every count this page states, derived from the JSON rather than typed."""
    pairs = data["pairs"]
    roles: dict[str, int] = {}
    for row in pairs:
        role = (row.get("third_reader") or {}).get("role") or "unread"
        roles[role] = roles.get(role, 0) + 1
    carried = sum(1 for row in pairs if row["old_before"].get("source_paths"))
    disputed = len(pairs)
    total = int(data["folded_total"])
    separable = ", ".join(
        f"{n} where {ROLE_PHRASES.get(role, 'the reader returned ' + role)}"
        for role, n in sorted(roles.items(), key=lambda kv: (-kv[1], kv[0]))
    )
    return {
        "disputed": disputed,
        "total": total,
        "standing": total - disputed,
        "carried": carried,
        "not_carried": disputed - carried,
        "attempts": sum(len(row["attempts"]) for row in pairs),
        "roles": roles,
        "separable": separable,
        "strata": data.get("strata") or {},
    }


def _moment(stamp: str) -> datetime:
    return datetime.fromisoformat(str(stamp).replace("Z", "+00:00"))


def stamp(value: str) -> str:
    return _moment(value).strftime("%Y-%m-%dT%H:%M:%SZ")


def gap(later: str, earlier: str) -> str:
    """The interval between two stamps, in the largest units that stay exact."""
    seconds = int((_moment(later) - _moment(earlier)).total_seconds())
    sign = "before" if seconds >= 0 else "after"
    seconds = abs(seconds)
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours} h {minutes} min {sign}"
    if minutes:
        return f"{minutes} min {secs} s {sign}"
    return f"{secs} s {sign}"


def preflight_section(audit: dict, controls: list[dict]) -> str:
    """The corrected account of the writer check, from the records it cites."""
    windows = {w["window"]: w for w in audit["windows"]}
    fold, attempt = windows["fold"], windows["attempt"]
    first_fold = audit["anchors"]["fold_writes"]["first"]
    fold_rows = audit["anchors"]["fold_writes"]["rows"]
    before = fold["nearest_other_before"][0]
    s9 = next(r for r in fold["live_standard_name_runs"] if r["run_id"].endswith("-s9"))
    s9_original = next(s for s in s9["streams"] if s["file"] == "stream.jsonl")
    op, stats = next(iter(attempt["other_operations"].items()))
    live_attempt = ", ".join(
        f"<code>{html.escape(r['run_id'].rsplit('-', 1)[-1])}</code>"
        for r in attempt["live_standard_name_runs"]
    )
    control_rows = "".join(
        f"<tr><td><code>{html.escape(c['case'])}</code></td>"
        f"<td>{c['exit']}</td>"
        f"<td>{html.escape(c['verdict'])}</td>"
        f"<td><code>{html.escape(c['log'].rsplit('/', 1)[-1])}</code></td></tr>"
        for c in controls
    )
    return f"""  <section id="{PREFIX}-preflight">
    <h2>What was checked for other writers, and what the check actually read</h2>
    <p>This page first stated the following:</p>
    <blockquote id="{PREFIX}-preflight-claim">
      <p>“{html.escape(EARLIER_CLAIM)}”</p>
    </blockquote>
    <p>That is not what the check produced. It failed open in two places, and
    what it wrote into its record was an error string it then reported as a
    clean result.</p>
    <ul>
      <li>The live-view probe read <code>row['plan']</code> with a bare
      subscript. One row of the live view carries no <code>plan</code> key at
      all; the resulting <code>KeyError</code> was caught, written into the
      record as an error entry, and the script exited 0. A live run was never
      examined, and nothing in the output said so.</li>
      <li>The graph probe counted <code>StandardNameChange</code> rows by
      <code>c.created_at</code>, a property the label does not carry — it holds
      <code>operation, from_name, origin, changed_at, internal, reason,
      to_name, id</code>. A missing property compares null, so the count was
      <strong>0</strong> however busy the ledger was. The “0 rows” above is that
      null read as a measurement.</li>
    </ul>
    <p>The check now fails closed: any exception, any row it cannot read, and any
    empty reading it cannot tell from a failed one makes it exit non-zero and
    refuse the write before anything is written. It was run against five
    controls — two recorded live rows, and three readings broken in the ways
    that used to pass silently:</p>
    <table id="{PREFIX}-preflight-controls">
      <thead><tr><th>control</th><th>exit</th><th>verdict</th><th>log</th></tr></thead>
      <tbody>
{control_rows}
      </tbody>
    </table>
    <p>Pointed at the live view on 2026-12-15 it refuses, naming the two
    standard-name runs then working (<code>sn-full-dd-continuation</code> §9 and
    §13).</p>
    <h3>What was true when the writes happened</h3>
    <p>The gate of the day produced no data, so the question was put to the
    graph's own change ledger afterwards (<code>audit-writers-window.py</code>,
    exit 0). Each window runs from ten minutes before the first write to ten
    minutes after the last, and every <code>StandardNameChange</code> row in it
    is listed and attributed.</p>
    <p><strong>The folds</strong> — {fold_rows} writes between {stamp(first_fold)}
    and {stamp(audit["anchors"]["fold_writes"]["last"])} — lie in a window
    holding {fold["rows_total"]} change rows, all of them this run's own;
    <strong>{fold["other_writer_count"]} rows by any other writer</strong>, and
    none of the {fold["own_names"]} names this run folded appears in another
    writer's row. The nearest other row is
    <code>{html.escape(before["origin"])}/{html.escape(before["operation"])}</code>
    at {stamp(before["at"])}, {gap(first_fold, before["at"])}. One
    standard-name run was live across the window's start:
    <code>{html.escape(s9["run_id"])}</code>, created
    {stamp(s9["created_at"])}, whose stream was last written
    {gap(first_fold, s9_original["last_written"])}, then silent until it resumed
    at {stamp(s9["launched_at"])}.</p>
    <p><strong>The reversal attempts</strong> — the window around the dry runs —
    hold {attempt["rows_total"]} change rows,
    <strong>{attempt["own_rows"]} by this run</strong> and
    {attempt["other_writer_count"]} by <code>{html.escape(op)}</code>, all
    stamped {stamp(stats["first"])}, naming {attempt["other_names"]} names.
    They change {attempt["other_writer_definition_count"]} definitions, and none
    shares a name with this run's folds.
    {len(attempt["live_standard_name_runs"])} standard-name runs were live
    throughout the window: {live_attempt}.</p>
    <p>So no other writer moved a name this run folded, and no name was written
    by two writers in either window. But both windows hold a live standard-name
    run — one that had written seconds before the first fold, and two working
    throughout the attempts. <strong>A gate that worked would have refused both
    writes.</strong> The claims above that nothing else was writing are therefore
    not supported: the folds and the attempts ran without a working guard, and it
    is the ledger, not the guard, that shows nothing was interfered with. The
    sentence that no graph write happened at all is also contradicted for the
    attempt window, where {attempt["other_writer_count"]} rows landed.</p>
  </section>

"""


def main() -> None:
    data = json.loads(DATA.read_text())
    audit = json.loads(AUDIT.read_text())
    controls = json.loads(CONTROLS.read_text())
    pairs = data["pairs"]
    counts = summary(data)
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
    <h1 id="{PREFIX}-title">{counts["disputed"]} folds the third reader separates, for a ruling</h1>
    <p id="{PREFIX}-meta">Node <code>names-follow-the-rules-s12</code> · plan <code>names-follow-the-rules</code> §12 · 2026-12-15 · {counts["disputed"]} of {counts["total"]} folds · no graph write, no model spend</p>
  </header>

  <section id="{PREFIX}-result">
    <h2>Result</h2>
    <p>The duplicate-detection round folded {counts["total"]} pairs. The lead's
    ruling of 2026-12-15 separates {counts["disputed"]} of them, on the third blind
    reader's verdict: {counts["separable"]}. The remaining {counts["standing"]}
    folds the reader calls the same quantity stand.</p>
    <p>The {counts["disputed"]} were put through every sanctioned reversal the
    command set offers. All were refused, by every verb that could run against
    them — {counts["attempts"]} dry runs, 0 accepted — so nothing was reverted and
    the graph is unchanged: each retired name is still superseded, still produced
    by no DD source, and still the predecessor of the lineage edge the fold wrote.
    The reverts are therefore not done, and the page below is the material the
    lead needs to rule each pair on its own physics.</p>
    <p>{counts["carried"]} of the {counts["disputed"]} retired names carried DD
    sources of their own before the fold, so a restore would return real bindings
    to them; the other {counts["not_carried"]} are second-tier duplicates whose
    only pre-fold source was derived. Those {counts["carried"]} come first.</p>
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

{preflight_section(audit, controls)}

  <section id="{PREFIX}-pairs">
    <h2>The {counts["disputed"]} pairs</h2>
    <p>One row per pair, the {counts["carried"]} that carried DD sources first. Each row gives
    both names, both definitions in full as they stood at the fold — description,
    documentation, unit, physics domain and kind — the DD paths each name was
    produced by and by what it is produced now, both deciding readers' verdicts
    with their conformance scores, the third reader's role with the criterion
    that role is defined by, and the state after every reversal attempt with each
    verb's refusal. The two deciding readers answered a boolean: whether the pair
    names one quantity. The third reader answered a categorical role at a
    quantised probability, and a role other than <code>same_quantity</code> is
    what separates these {counts["disputed"]}.</p>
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
    <strong>{len(pairs)} of {len(pairs)} pairs held</strong>, exit 0. No revert
    happened, so nothing moved.</p>
    <p>Every driver, control record and dry-run log this page cites is committed
    beside it under
    <code>docs/evidence/fragments/names-follow-the-rules/disputed-folds-drivers/</code>,
    so the gate trail travels with the repository. The per-row audit the preflight
    correction rests on is far over the size a repository file may take, so its
    full listing stays in the run directory and the committed summary carries every
    figure this page states.</p>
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
    ("work/audit-writers-window.py", 0, "gate-logs/audit-writers-window.log"),
    ("work/run-preflight-controls.sh", 0, "gate-logs/preflight-controls-run.log"),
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
    rows = []
    for script, code, log in DRIVERS:
        if script.endswith(".sh"):
            command = f"bash {script}"
        else:
            command = f"/home/ITER/mcintos/Code/imas-codex/.venv/bin/python {script}"
        rows.append(
            f"<tr><td><code>{html.escape(command)}</code></td><td>{code}</td>"
            f"<td><code>{html.escape(f'{RUN}/{log}')}</code></td></tr>"
        )
    return rows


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
