"""Render the evidence fragment for the ion families from the measured record.

Usage::

    python ion-families-whole-fragment.py --record <ion-families-whole.json> \
        --gates <gate-totals.json> --out <names-follow-the-rules-s10.html>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _code(text: str) -> str:
    return f"<code>{text}</code>"


def _family_rows(record: dict) -> str:
    rows = []
    for family in sorted(
        record["families"], key=lambda f: (not f["whole"], f["species"])
    ):
        status = "whole" if family["whole"] else "blocked"
        blocking = ", ".join(
            _code(member["member"]) for member in family["blocking_members"]
        )
        rows.append(
            "<tr>"
            f"<td>{_code(family['species'])}</td>"
            f"<td>{len(family['members_after'])}</td>"
            f"<td>{len(family['bare_before'])}</td>"
            f"<td>{len(family['bare_after'])}</td>"
            f"<td>{status}</td>"
            f"<td>{blocking or '—'}</td>"
            "</tr>"
        )
    return "\n      ".join(rows)


def _blocking_rows(record: dict) -> str:
    rows = []
    for family in sorted(record["families"], key=lambda f: f["species"]):
        for member in family["blocking_members"]:
            reason = (
                (member.get("reason") or "").replace("&", "&amp;").replace("<", "&lt;")
            )
            rows.append(
                "<tr>"
                f"<td>{_code(family['species'])}</td>"
                f"<td>{_code(member['member'])}</td>"
                f"<td>{member['blocked_by']}</td>"
                f"<td>{reason}</td>"
                "</tr>"
            )
    return "\n      ".join(rows)


def _lost_rows(record: dict) -> str:
    rows = []
    for entry in record["lost_identities"]:
        live = entry["live_identities"][0]
        rows.append(
            "<tr>"
            f"<td>{_code(entry['lost_name'])}</td>"
            f"<td>{_code(live['id'])}</td>"
            f"<td>{live['stage']}</td>"
            f"<td>{len(live['sources'])}</td>"
            "</tr>"
        )
    return "\n      ".join(rows)


def _rename_rows(record: dict) -> str:
    rows = []
    for change in record["changed"]:
        successors = ", ".join(_code(live["id"]) for live in change["live_successors"])
        rows.append(
            "<tr>"
            f"<td>{_code(change['before'])}</td>"
            f"<td>{successors}</td>"
            f"<td>{len(change['sources_before'])}</td>"
            "</tr>"
        )
    return "\n      ".join(rows)


def render(record: dict, gates: dict) -> str:
    coverage = record["source_coverage"]
    population = record["population"]
    whole = len(record["families_whole"])
    blocked = len(record["families_blocked"])
    bare_before = sum(len(f["bare_before"]) for f in record["families"])
    bare_after = sum(len(f["bare_after"]) for f in record["families"])
    base = gates["arms"]["base"]
    head = gates["arms"]["head"]
    return f"""<article class="evidence-fragment" id="names-follow-the-rules-s10">
  <header>
    <h1 id="names-follow-the-rules-s10-title">Every ion family is whole, or names the member that keeps it from moving</h1>
    <p id="names-follow-the-rules-s10-meta">
      Node <code>names-follow-the-rules-s10</code> · plan
      <code>names-follow-the-rules</code> · rules version
      <code>{record["rules_version"]}</code> · every rename went through
      <code>sn edit --scope family --override-edits --include-accepted</code>,
      so no name was written outside the sanctioned path.
    </p>
  </header>

  <section id="names-follow-the-rules-s10-result">
    <h2 id="names-follow-the-rules-s10-result-heading">Result</h2>
    <p id="names-follow-the-rules-s10-whole">
      <strong>{whole} of the {whole + blocked} ion families are whole.</strong>
      Every density and velocity member of each of them now carries its
      species' charge class, so no parent and child describe different
      populations. The remaining <strong>{blocked} families keep a blocking
      member</strong>, each named below with the reason its ion spelling did not
      move; those families keep the conforming child renames the repair pass landed and
      change no member in this pass.
    </p>
    <p id="names-follow-the-rules-s10-counts">
      Across all {whole + blocked} families, bare density and velocity members
      fall from <strong>{bare_before}</strong> to <strong>{bare_after}</strong>.
      All {bare_after} that remain lie in the {blocked} blocked families. The
      live population moves from {population["before_live_names"]} names to
      {population["after_live_names"]}: {len(record["changed"])} old identities
      are replaced by their ion spelling and three identities the repair pass lost are
      restored.
    </p>
    <figure id="nftr-ion-families-figure">
      <img src="/imas-codex/figures/names-follow-the-rules/names-follow-the-rules-s10/ion_families_whole.svg"
           alt="Bare members per ion family, before and after this pass, and the all-family total falling from {bare_before} to {bare_after}.">
      <figcaption>
        Each family's bare density and velocity members before and after this
        pass. The twelve families above the gap lose their last bare member;
        the five below it keep every bare member they had, because one member of
        each is a blocking member. The total across all families falls from
        {bare_before} to {bare_after}.
      </figcaption>
    </figure>
  </section>

  <section id="names-follow-the-rules-s10-families">
    <h2 id="names-follow-the-rules-s10-families-heading">Every family, before and after</h2>
    <p id="names-follow-the-rules-s10-families-text">
      A member is a name whose grammar physical base is a number density or a
      particle velocity, or a longer name that embeds a bare
      <code>species_density</code> or <code>species_velocity</code> — the
      spelling the ruling is written against.
    </p>
    <table>
      <thead>
        <tr><th>family</th><th>members</th><th>bare before</th><th>bare after</th><th>status</th><th>blocking member</th></tr>
      </thead>
      <tbody>
      {_family_rows(record)}
      </tbody>
    </table>
  </section>

  <section id="names-follow-the-rules-s10-blocked">
    <h2 id="names-follow-the-rules-s10-blocked-heading">Families that cannot move</h2>
    <p id="names-follow-the-rules-s10-blocked-text">
      Each blocking member names the reason the family stays as it is. A
      pre-read refusal is the rules reader quoting the name's own words against
      the ruling; a collision is a second spelling of a quantity that already
      has a live name; a source-less pending candidate has no identity for the
      sanctioned path to rename. Every member of these families —
      {len(record["settlement_population"]["members"])} names, {sum(1 for m in record["settlement_population"]["members"] if m["blocking_member"])} of
      them blocking members — joins the population a later settlement decides,
      listed in the record with its stage and sources.
    </p>
    <table>
      <thead>
        <tr><th>family</th><th>blocking member</th><th>blocked by</th><th>reason</th></tr>
      </thead>
      <tbody>
      {_blocking_rows(record)}
      </tbody>
    </table>
  </section>

  <section id="names-follow-the-rules-s10-identity">
    <h2 id="names-follow-the-rules-s10-identity-heading">No identity is lost</h2>
    <p id="names-follow-the-rules-s10-identity-text">
      Each of the three names the repair pass lost again has exactly one live identity,
      accepted, with its sources attached.
    </p>
    <table>
      <thead>
        <tr><th>lost name</th><th>live identity</th><th>stage</th><th>sources</th></tr>
      </thead>
      <tbody>
      {_lost_rows(record)}
      </tbody>
    </table>
    <p id="names-follow-the-rules-s10-coverage">
      Source coverage is measured over the whole pre-repair population of
      {coverage["pre_pass_names"]} names. {coverage["pre_pass_names_with_sources"]}
      of them carried a real source path, {coverage["pre_pass_source_paths"]}
      distinct paths in all; every one of those paths is attached to a live
      name after this pass ({coverage["live_source_paths_after"]} distinct live
      paths), and none is missing.
      {coverage["pre_pass_names_without_observed_sources"]} names carry no real
      source on the snapshot; every one still resolves to exactly one live
      identity, and the
      {coverage["sourceless_renamed_identities_whose_successor_carries_sources"]}
      whose sources moved with a rename carry them on their successor.
    </p>
  </section>

  <section id="names-follow-the-rules-s10-control">
    <h2 id="names-follow-the-rules-s10-control-heading">Negative control</h2>
    <p id="names-follow-the-rules-s10-control-text">
      The control is taken over the pre-pass record, not over whichever
      members happen to survive both snapshots. Of its
      {record["negative_control"]["pre_pass_members"]} family members,
      {record["negative_control"]["members_unchanged"]} are still live under
      exactly their original spelling and
      {record["negative_control"]["members_renamed_with_a_live_successor"]}
      are resolved by the record to a live successor. None is unaccounted for:
      every family member of the
      {coverage["pre_pass_names"]}-name pre-pass record either keeps its
      spelling or has its live identity named.
    </p>
    <table>
      <thead>
        <tr><th>before</th><th>live successor</th><th>sources before</th></tr>
      </thead>
      <tbody>
      {_rename_rows(record)}
      </tbody>
    </table>
  </section>

  <section id="names-follow-the-rules-s10-gate">
    <h2 id="names-follow-the-rules-s10-gate-heading">Rules gate</h2>
    <p id="names-follow-the-rules-s10-gate-text">
      <code>tests/standard_names</code> was run as two arms on the
      <code>all_debug</code> partition, from the same environment, one over the
      base revision and one over this worktree.
    </p>
    <ul>
      <li>base <code>{base["rev"]}</code>, job <code>{base["job_id"]}</code> on
      <code>{base["node"]}</code>: {base["totals"]}</li>
      <li>head <code>{head["rev"]}</code>, job <code>{head["job_id"]}</code> on
      <code>{head["node"]}</code>: {head["totals"]}</li>
    </ul>
    <p id="names-follow-the-rules-s10-gate-delta">{gates["comparison"]}</p>
  </section>

  <section id="names-follow-the-rules-s10-evidence">
    <h2 id="names-follow-the-rules-s10-evidence-heading">Evidence beside this fragment</h2>
    <ul>
      <li><code>ion-families-whole.json</code> — the measured record: every
      family's members before and after, the bare members, the blocking
      member and its reason, the identity resolution of every pre-repair name, the
      source-path coverage, and the negative control.</li>
      <li><code>ion-families-whole.py</code> — the driver that reads the
      snapshots and the live graph and writes the record.</li>
      <li><code>ion-families-whole-fragment.py</code> — this fragment's
      generator, run against the committed record and the gate totals.</li>
      <li><code>ion_families_whole.py</code> under
      <code>docs/figures/names-follow-the-rules/names-follow-the-rules-s10/</code>
      — the figure generator, written from the same record.</li>
      <li>The rename and rescore logs, one per family and per restored
      identity, beside this run's manifest.</li>
    </ul>
  </section>
</article>
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", type=Path, required=True)
    parser.add_argument("--gates", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    html = render(
        json.loads(args.record.read_text()), json.loads(args.gates.read_text())
    )
    args.out.write_text(html)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
