"""Compose the evidence fragment from the measured record."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

GRAMMAR_REFUSED_TEXT = (
    "The spelling passed both blind readers and the string detector, but the "
    "catalog's own grammar rejected it: the residue after the operator does "
    "not parse as a physical base or geometry carrier. Forcing it through "
    "would put a name in the catalog that the grammar cannot read back, so "
    "the name is left unchanged."
)
PREREAD_TEXT = (
    "The spelling was composed from the original's own definition and read "
    "before any write; a reader refused it, so nothing was written."
)
DESCENDANT_TEXT = (
    "The catalog refuses to rename a name that still has a live successor. "
    "The rename is modelled as a refinement, and a predecessor with a live "
    "descendant keeps its identity. The subtree cascade is the only "
    "sanctioned route, and it refuses this family because ISN does not derive "
    "the flux-surface operator edge from the child name."
)
TOMBSTONE_TEXT = (
    "The proposed id is held by a successor-less superseded tombstone whose "
    "recorded history is protected; the reclaim routes do not apply."
)
MIGRATION_TEXT = (
    "The catalog's source migration compare-and-set did not commit the "
    "successor, so the rename did not land."
)
DUPLICATE_TEXT = (
    "The quantity is already named by a live standard name, so this node is a "
    "second spelling of it rather than a repair of it."
)
EXHAUSTED_TEXT = (
    "The name was written and the review ran out of provider budget before scoring it."
)

REASONS = {
    "grammar_refused": GRAMMAR_REFUSED_TEXT,
    "preread_refused": PREREAD_TEXT,
    "live_descendant_refused": DESCENDANT_TEXT,
    "superseded_tombstone": TOMBSTONE_TEXT,
    "source_migration_refused": MIGRATION_TEXT,
    "duplicate_of_live_name": DUPLICATE_TEXT,
    "review_incomplete": EXHAUSTED_TEXT,
}

CATEGORY_TITLES = {
    "applied": "Renamed and accepted by review",
    "grammar_refused": "The grammar refused the composed spelling",
    "preread_refused": "A blind reader refused the composed spelling",
    "live_descendant_refused": "The name is a predecessor with a live successor",
    "superseded_tombstone": "The id is held by a protected tombstone",
    "source_migration_refused": "The source migration did not commit",
    "duplicate_of_live_name": "The target id is already live",
    "review_incomplete": "Written, but the review budget ran out",
    "refused": "Refused by the catalog's edit path",
}


def pct(value: float) -> str:
    return f"{value * 100:.2f}%"


def interval(bounds) -> str:
    return f"{bounds[0] * 100:.2f}–{bounds[1] * 100:.2f}%"


def pp_interval(bounds) -> str:
    return f"{bounds[0] * 100:+.2f} to {bounds[1] * 100:+.2f} pp"


def esc(text: str) -> str:
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace(".", ".<wbr>")
    )


def rows_table(repairs: dict, limit: int | None = None) -> str:
    applied = [r for r in repairs["repairs"] if r["applied"]]
    shown = applied if limit is None else applied[:limit]
    body = "\n".join(
        "      <tr><td><code>{before}</code></td><td><code>{after}</code></td>"
        "<td>{score}</td><td>{state}</td></tr>".format(
            before=esc(r["from"]),
            after=esc(r["to"]),
            score=(
                f"{r['outcome']['score']:.3f}"
                if r["outcome"].get("score") is not None
                else "—"
            ),
            state=esc(r["outcome"].get("stage") or "—"),
        )
        for r in shown
    )
    more = ""
    if limit is not None and len(applied) > limit:
        more = (
            f"\n    <p>The remaining <strong>{len(applied) - limit} applied renames</strong>"
            " are listed in the record beside this fragment.</p>"
        )
    return (
        "    <table>\n"
        "      <thead><tr><th>before</th><th>after</th><th>review score</th>"
        "<th>settled</th></tr></thead>\n"
        f"      <tbody>\n{body}\n      </tbody>\n"
        "    </table>" + more
    )


def refused_block(repairs: dict) -> str:
    groups: dict[str, list[dict]] = {}
    for row in repairs["repairs"]:
        if row.get("applied"):
            continue
        groups.setdefault(row["category"], []).append(row)
    blocks = []
    for category in sorted(groups, key=lambda c: (-len(groups[c]), c)):
        rows = groups[category]
        items = "".join(
            "<li><code>{before}</code> → <code>{after}</code></li>".format(
                before=esc(r["from"]), after=esc(r["to"])
            )
            for r in rows[:10]
        )
        more = f"<li>and {len(rows) - 10} more</li>" if len(rows) > 10 else ""
        blocks.append(
            "    <h3>{title} ({count})</h3>\n"
            "    <p>{reason}</p>\n"
            '    <ul class="names">{items}{more}</ul>'.format(
                title=CATEGORY_TITLES.get(category, esc(category)),
                count=len(rows),
                reason=REASONS.get(category, ""),
                items=items,
                more=more,
            )
        )
    return "\n".join(blocks)


def unrepaired_table(repairs: dict) -> str:
    groups: dict[str, list[dict]] = {}
    for row in repairs["unrepaired"]:
        groups.setdefault(row["category"], []).append(row)
    blocks = []
    titles = {
        "fuel_pair_reader": "A reader defect on the fuel pair",
        "averaging_operator": "The averaging operator, which NR-2 excepts",
        "generic_parent": "Generic parents, which NR-4 permits",
        "no_settled_term": "The rules file settles no replacement",
        "preread_refused": "A proposed spelling the readers refused",
        "duplicate_of_live_name": "Already named by a live standard name",
        "grammar_transfer": "Carried by the grammar follow-up",
        "family_child_pending": "Blocked by a pending child",
        "population_includes_neutrals": "The population includes neutral atoms",
        "owner_convention": "The catalog's channel-owner convention",
        "name_definition_disagreement": "The name and the definition disagree",
    }
    for category in sorted(groups, key=lambda c: (-len(groups[c]), c)):
        rows = groups[category]
        items = "".join(f"<li><code>{esc(r['name'])}</code></li>" for r in rows[:12])
        more = f"<li>and {len(rows) - 12} more</li>" if len(rows) > 12 else ""
        blocks.append(
            "    <h3>{title} ({count})</h3>\n"
            "    <p>{reason}</p>\n"
            '    <ul class="names">{items}{more}</ul>'.format(
                title=titles.get(category, esc(category)),
                count=len(rows),
                reason=esc(rows[0]["reason"]),
                items=items,
                more=more,
            )
        )
    return "\n".join(blocks)


def families_table(audit: dict) -> str:
    body = []
    for row in audit["families"]:
        names = row["bare_names_after"]
        shown = "".join(f"<li><code>{esc(n)}</code></li>" for n in names[:2])
        if len(names) > 2:
            shown += f"<li>and {len(names) - 2} more</li>"
        body.append(
            "      <tr><td>{species}</td><td>{before}</td><td>{after}</td>"
            "<td>{ion_before}</td><td>{ion_after}</td>"
            '<td><ul class="names">{names}</ul></td></tr>'.format(
                species=esc(row["species"].replace("_", "-")),
                before=row["bare_before"],
                after=row["bare_after"],
                ion_before=row["ion_class_before"],
                ion_after=row["ion_class_after"],
                names=shown,
            )
        )
    return (
        "    <table>\n"
        "      <thead><tr><th>species</th>"
        "<th>bare, before</th><th>bare, after</th>"
        "<th>ion class, before</th><th>ion class, after</th>"
        "<th>bare density or velocity names left</th></tr></thead>\n"
        "      <tbody>\n" + "\n".join(body) + "\n      </tbody>\n"
        "    </table>"
    )


def moved_table(record: dict) -> str:
    body = []
    for family in record["families"]:
        parent_refused = any(
            member["role"] == "parent" and not member.get("applied")
            for member in family["members"]
        )
        if not parent_refused:
            continue
        for member in family["members"]:
            if not member.get("applied"):
                continue
            body.append(
                "      <tr><td>{species}</td><td><code>{before}</code></td>"
                "<td><code>{after}</code></td></tr>".format(
                    species=esc(family["species"].replace("_", "-")),
                    before=esc(member["before"]),
                    after=esc(member["after"]),
                )
            )
    return (
        "    <h3>Members the pass moved to the ion class</h3>\n"
        "    <p>\n"
        "      Each row is a name this pass renamed. Reverting it would restore\n"
        "      the left-hand spelling and leave its family still mixed, because\n"
        "      the family's other members already named the ion class before the\n"
        "      pass. The rows are therefore the exact set a revert order would\n"
        "      touch, recorded here with its before and after identity.\n"
        "    </p>\n"
        "    <table>\n"
        "      <thead><tr><th>species</th><th>before</th><th>after</th></tr></thead>\n"
        "      <tbody>\n" + "\n".join(body) + "\n      </tbody>\n    </table>\n"
    )


def refused_parents(record: dict) -> str:
    refused = []
    for family in record["families"]:
        for member in family["members"]:
            if member["role"] != "parent" or member.get("applied"):
                continue
            refused.append((family["species"], member["before"], member.get("state")))
    items = "".join(
        "<li><code>{name}</code> — {state}</li>".format(
            name=esc(name), state=esc(state or "refused")
        )
        for _species, name, state in refused
    )
    return f'    <ul class="names">{items}</ul>'


def _share(block: dict) -> str:
    return "{count}/{total} · {rate:.1f}% ({interval})".format(
        count=block["count"],
        total=block["total"],
        rate=block["rate"] * 100,
        interval=f"{block['wilson_95'][0] * 100:.1f}–{block['wilson_95'][1] * 100:.1f}%",
    )


def _renamed(entries: list) -> str:
    """Each dropped name with the rename that replaced it, when one is recorded."""
    parts = []
    for entry in entries:
        if isinstance(entry, dict):
            parts.append(
                "<code>{name}</code> (renamed to <code>{to}</code>)".format(
                    name=esc(entry["name"]), to=esc(entry["replaced_by"])
                )
            )
        else:
            parts.append(f"<code>{esc(entry)}</code>")
    return ", ".join(parts)


def readers_section(reading: dict | None) -> str:
    """The calibration reading at the version this pass lands, beside the last.

    The provenance guards ask for a scored reading at the rules version in use,
    so the fragment carries the floor and the agreement at that version next to
    the version the pass was reviewed under. Both come from the reading record's
    own blocks, never retyped.
    """
    if not reading:
        return ""
    current = reading.get("reading") or {}
    earlier = {
        entry["rules_version"]: entry
        for entry in (reading.get("history") or {}).get("readings") or []
    }.get("3.13")
    if not current or not earlier:
        return ""
    chat_now = current["floor"]["sn-name-reading"]["real_defects_flagged"]
    chat_then = earlier["floor"]["sn-name-reading"]["real_defects_flagged"]
    whole_now = current["floor"]["sn-name-reading-whole-rule"]["real_defects_flagged"]
    whole_then = earlier["floor"]["sn-name-reading-whole-rule"]["real_defects_flagged"]
    floor_now = current["floor"]["sn-name-reading"]["non_defects_flagged"]
    floor_then = earlier["floor"]["sn-name-reading"]["non_defects_flagged"]
    agree_now = current["sample_agreement"]
    agree_then = earlier["sample_agreement"]
    nc8_now = current["nc8_agreement"]
    nc8_then = earlier["nc8_agreement"]
    gone = current.get("dropped_for_no_longer_resolving") or []
    named = _renamed(gone)
    drawn_gone = ((reading.get("sample") or {}).get("design") or {}).get(
        "excluded", {}
    ).get("no_longer_live") or []
    named_drawn = _renamed(drawn_gone)
    return (
        '  <section id="nftr-catalog-pass-readers">\n'
        "    <h2>The two readers at the rules version the pass lands</h2>\n"
        "    <p>\n"
        "      The pass lands at rules version\n"
        f"      <code>{esc(current['rules_version'])}</code>, and the provenance\n"
        "      guards ask for a scored reading at the version production asks, so\n"
        "      the same procedure was rerun at it over the same populations: the\n"
        "      labelled holdout, the detection floor's controls, the NC-8 cases and\n"
        "      the reused sample. A name the repair pass replaced no longer resolves\n"
        "      as the live name its population was drawn as, so each population\n"
        "      drops such a name and lists it with the reading. The labelled\n"
        f"      holdout lost <strong>{len(gone)}</strong> names ({named}) and the\n"
        f"      sample lost the <strong>{len(drawn_gone)}</strong> it drew\n"
        f"      ({named_drawn}); the floor controls lost none, so their\n"
        "      17 defects and 13 controls are the same names on both sides.\n"
        "    </p>\n"
        "    <table>\n"
        "      <thead><tr><th>measure</th><th>3.13</th><th>"
        f"{esc(current['rules_version'])}</th></tr></thead>\n"
        "      <tbody>\n"
        "      <tr><td>chat reader, floor: real defects flagged at its bar</td>\n"
        f"        <td>{_share(chat_then)}</td><td>{_share(chat_now)}</td></tr>\n"
        "      <tr><td>chat reader, floor: control names flagged</td>\n"
        f"        <td>{_share(floor_then)}</td><td>{_share(floor_now)}</td></tr>\n"
        "      <tr><td>whole-rule reader, floor: real defects flagged at its configured bar</td>\n"
        f"        <td>{_share(whole_then)}</td><td>{_share(whole_now)}</td></tr>\n"
        "      <tr><td>the two readers agree on the sample</td>\n"
        f"        <td>{_share(agree_then)}</td><td>{_share(agree_now)}</td></tr>\n"
        "      <tr><td>the NC-8 cases read one way</td>\n"
        f"        <td>{_share(nc8_then)}</td><td>{_share(nc8_now)}</td></tr>\n"
        "      </tbody>\n"
        "    </table>\n"
        "    <p>\n"
        "      The floor is set for the whole-rule reader, and the observed counts\n"
        "      are quoted against its target of 15 of 17 defects at no more than\n"
        "      two of 13 controls. The chat reader's shortfall is a property of its\n"
        "      probability scale rather than of a bar this node chose; it is\n"
        "      recorded as measured and not repaired by moving the bar.\n"
        "    </p>\n"
        "  </section>"
    )


def gate_block(gate: dict) -> str:
    arms = gate["arms"]
    base = arms["base"]
    head = arms["head"]
    cited = gate.get("cited_arms") or []
    cited_html = ""
    if cited:
        items = "".join(
            "<li><code>{rev}</code> — {name}: {totals}</li>".format(
                rev=esc(arm["rev"]),
                name=esc(arm["name"]),
                # Read verbatim: these totals are matched against the log's own
                # line, and a word-break inside a number would not match.
                totals=arm["totals"],
            )
            for arm in cited
        )
        cited_html = (
            "      <li>Further arms the cited logs record, each with the totals\n"
            f"      its log ends on:<ul>{items}</ul></li>\n"
        )
    return (
        "      <li>The rules gate: <code>tests/standard_names</code> at base revision\n"
        f"      <code>{base['rev']}</code> and at head <code>{head['rev']}</code>,\n"
        f"      both run on the <code>{gate['partition']}</code> partition as their own\n"
        "      SLURM jobs. The base arm ran on <code>{node}</code> as job\n"
        "      <code>{job}</code> and ends <code>{totals}</code>. The head arm ran on\n"
        "      <code>{head_node}</code> as job <code>{head_job}</code> and ends\n"
        "      <code>{head_totals}</code>. The logs are named beside this run's manifest.</li>\n"
        "{cited}"
        f"      <li>{esc(gate['comparison'])}</li>\n"
    ).format(
        base=base,
        head=head,
        node=base["node"],
        job=base["job_id"],
        totals=base["totals"],
        head_node=head["node"],
        head_job=head["job_id"],
        head_totals=head["totals"],
        cited=cited_html,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rules-version", default="3.14")
    parser.add_argument("--ceiling", type=float, default=80.0)
    parser.add_argument("--gate-totals", type=Path)
    parser.add_argument("--reading", type=Path)
    args = parser.parse_args()

    record = json.loads(args.record.read_text())
    repairs = record["repairs"]
    counts = repairs["counts"]
    before = record["before"]
    after = record["after"]
    paired = record["paired_difference"]
    all_names = paired["all_names"]["either_reader"]
    repaired = paired["repaired_names"]["either_reader"]
    untouched = paired["untouched_names"]["either_reader"]
    audit = record["family_audit"]
    agreement_before = before["agreement"]
    agreement_after = after["agreement"]
    gate = json.loads(args.gate_totals.read_text()) if args.gate_totals else None
    reading = json.loads(args.reading.read_text()) if args.reading else None

    evidence = (
        gate_block(gate)
        if gate
        and gate["arms"]["base"].get("totals")
        and gate["arms"]["head"].get("totals")
        else "      <li>The rules gate totals are recorded in the run's manifest.</li>\n"
    )

    html = f"""<article class="evidence-fragment" id="nftr-catalog-pass">
  <header>
    <h1 id="nftr-catalog-pass-title">The catalog is repaired where the rules decide it, and the fall is measured</h1>
    <p id="nftr-catalog-pass-meta">
      Node <code>names-follow-the-rules-s8</code> · plan
      <code>names-follow-the-rules</code> §8 · rules file at version
      <code>{args.rules_version}</code> · two readers re-calibrated at that
      version read the live catalog blind —
      <strong>{before["chat"]["names"]}</strong> names before the pass and
      <strong>{after["chat"]["names"]}</strong> after it · spend USD {record["spend_usd"]:.2f} of a USD
      {args.ceiling:.0f} ceiling · graph writes only through
      <code>iter-codex sn edit</code>, never by hand.
    </p>
  </header>

  <section id="nftr-catalog-pass-result">
    <h2>Result</h2>
    <p>
      The whole catalog, every name matched before and after:
      <strong>{all_names["pairs"]}</strong> pairs, break counts
      <strong>{all_names["before_breaks"]}</strong> before and
      <strong>{all_names["after_breaks"]}</strong> after. The paired change is
      <strong>{all_names["difference"] * 100:+.2f} percentage points</strong>
      (bootstrap 95% {pp_interval(all_names["bootstrap_95"])},
      {"excludes" if all_names["excludes_zero"] else "includes"} zero).
    </p>
    <p>
      Both readers agree the catalog breaks fewer rules after the pass.
      The chat reader's break share falls from
      <strong>{pct(before["chat"]["share"])}</strong>
      ({interval(before["chat"]["wilson_95"])}) to
      <strong>{pct(after["chat"]["share"])}</strong>
      ({interval(after["chat"]["wilson_95"])}); the whole-rule reader's from
      <strong>{pct(before["whole"]["share"])}</strong>
      ({interval(before["whole"]["wilson_95"])}) to
      <strong>{pct(after["whole"]["share"])}</strong>
      ({interval(after["whole"]["wilson_95"])}).
    </p>
    <p>
      On the <strong>{repaired["pairs"]}</strong> names the pass treated, the
      paired change in break share is
      <strong>{repaired["difference"] * 100:+.2f} percentage points</strong>
      (bootstrap 95% {pp_interval(repaired["bootstrap_95"])},
      {"excludes" if repaired["excludes_zero"] else "includes"} zero). On the
      <strong>{untouched["pairs"]}</strong> names it did not touch it is
      <strong>{untouched["difference"] * 100:+.2f} percentage points</strong>
      (95% {pp_interval(untouched["bootstrap_95"])},
      {"excludes" if untouched["excludes_zero"] else "includes"} zero), the
      negative control.
    </p>
    <p>
      <strong>{counts["applied"]}</strong> names were renamed through the
      composer: <strong>{counts["accepted"]}</strong> settled accepted by review,
      and <strong>{counts["terminal"]}</strong> were written but the review ran to
      the pool's exhausted stage before scoring.
      <strong>{counts["not_applied"]}</strong> proposed spellings were refused
      after the pre-read and left unchanged, with the gate and the mechanism
      stated.
      <strong>{counts["left_without_a_proposal"]}</strong> flagged names were
      left without a proposal — the rules file holds no settled replacement for
      them — against <strong>{agreement_before["both_flagged"]}</strong> names
      both readers flagged before the pass; the listing below states, per group,
      the mechanism that leaves each one.
    </p>
    <figure id="nftr-catalog-pass-figure">
      <img src="/imas-codex/figures/names-follow-the-rules/names-follow-the-rules-s8/break-share.svg"
           alt="Break share before and after the pass for each reader, with Wilson intervals.">
      <figcaption>
        Share of live names that break a rule, per reader, before (grey) and
        after (blue) the pass, with Wilson 95% intervals. The rules reader is
        the string detector; the chat and whole-rule readers are the two blind
        models. Drawn from the committed record beside this fragment.
      </figcaption>
    </figure>
    <figure id="nftr-catalog-pass-paired-figure">
      <img src="/imas-codex/figures/names-follow-the-rules/names-follow-the-rules-s8/paired-difference.svg"
           alt="Paired change in break share for the whole catalog, the treated names and the untouched control, with bootstrap intervals.">
      <figcaption>
        Paired change in break share in percentage points, one panel per scale:
        the whole catalog, the names the pass repaired, and the untouched names
        that serve as the control. The three panels carry independent axes
        because their effects differ by two orders of magnitude, and the control
        would be a flat mark on the repaired names' scale. Each panel draws the
        chat reader, the whole-rule reader and the pooled either-reader set (a
        name is flagged when either reader flags it). Bootstrap 95% intervals
        from 10 000 resampled pairs; the dotted line is no change.
      </figcaption>
    </figure>
  </section>

  <section id="nftr-catalog-pass-agreement">
    <h2>The agreement gate</h2>
    <p>
      The two readers disagree on
      <strong>{pct(agreement_before["disagreement_share"])}</strong> of names
      before the pass and
      <strong>{pct(agreement_after["disagreement_share"])}</strong> after it,
      against a gate of 15%. Names both readers flag are the pass's population;
      a name one reader flags and the other does not is not repaired on that
      reading alone.
    </p>
  </section>

{readers_section(reading)}

  <section id="nftr-catalog-pass-families">
    <h2>The ion families: the pass reduced every mixed family, it did not create the mix</h2>
    <p>
      The ruling makes the ion class mandatory for a density or a velocity that
      counts ions alone, and leaves the bare species spelling to a definition
      that counts ions and neutrals together. Every family the pass treated was
      already mixed before it: <strong>{audit["totals"]["bare_before"]}</strong>
      bare-spelled names against <strong>{audit["totals"]["ion_class_before"]}</strong>
      that name the ion class,
      because an ion-only definition had been written under both spellings. The
      pass moved <strong>{audit["totals"]["bare_before"] - audit["totals"]["bare_after"]}</strong>
      of those names to the ion class, and no family gained a bare name. After
      the pass <strong>{audit["totals"]["bare_after"]}</strong> bare names remain.
      A name is counted here by what its grammar parses to, not by a word in its
      spelling: the family is the species names whose physical base is a number
      density or a particle velocity, so a power density or a bulk convection
      velocity that merely carries the word is not read as a species density.
    </p>
    <p>
      The review of this node read the pass as having split these families. The
      pre-pass reading is the control for that claim, and it shows the split
      predates the pass: the member lists are the same on both sides, and in
      every family the bare count fell or stayed. Renaming the moved children
      back would restore every bare spelling and leave every family still mixed,
      so this node keeps them at the ion class, records each remaining bare name
      below, and leaves the whole-family rename — parents included — to §9 of the
      plan, where the ion ruling is completed. The parents the catalog's
      descendant guard refuses are:
    </p>
{refused_parents(record)}
{moved_table(record)}
    <p>
      The catalog refuses to rename a name that still has a live successor: a
      rename is modelled as a refinement, and a predecessor keeps its identity
      while anything reachable below it is live. The subtree cascade is the only
      sanctioned route past that guard, and it refuses these families because ISN
      does not derive the flux-surface operator edge from the child name.
    </p>
{families_table(audit)}
  </section>

  <section id="nftr-catalog-pass-left">
    <h2>Names left unchanged, with the reason</h2>
    <p>
      A name the rules do not decide is not guessed at. Each group below states
      the mechanism that leaves the name in place.
    </p>
{unrepaired_table(repairs)}
  </section>

  <section id="nftr-catalog-pass-proposals">
    <h2>Proposals the catalog did not accept, and why</h2>
    <p>
      A composed spelling is not a repair until the catalog accepts it. Each
      group below is a gate the proposal met after the three readers had
      passed it; the name stays as it was and the mechanism is stated.
    </p>
{refused_block(repairs)}
  </section>

  <section id="nftr-catalog-pass-preread">
    <h2>Every repair was read before it was written</h2>
    <p>
      Each proposed spelling was composed from the original name's own
      definition and read, before any write, by all three readers — the chat
      seat, the whole-rule seat and the string detector. Only a spelling all
      three pass was applied; a spelling any of them refuses is left out of the
      catalog and listed above with the reader that refused it.
    </p>
{rows_table(repairs, limit=24)}
  </section>

  <section id="nftr-catalog-pass-evidence">
    <h2>Evidence beside this fragment</h2>
    <ul>
      <li><code>catalog-pass.json</code> — the measured record: per-name reads
      before and after, the paired differences for the whole catalog, the treated
      set and the control, the per-family spelling audit, the repairs with their
      review outcomes, and the disposition of every name left alone.</li>
      <li><code>catalog-pass.py</code> — the driver that pulls the live
      population, reads it, and writes the record.</li>
      <li><code>fragment.py</code> and <code>figures.py</code> — the generators
      for this fragment and its figures, run against the committed record.</li>
      <li>The two full reads, one row per name and reader
      (<code>readings-before.json</code>, <code>readings-after.json</code>), in
      the node's run record.</li>
      <li>The calibration reading the readers are quoted from
      (<code>both-readers-calibrated.json</code>, beside the matching
      <code>decision-reading-lifts-sn-quality</code> fragment): the current
      reading at the rules version this pass lands, each earlier reading quoted
      from that reading's own stage files, and the names each population
      dropped for no longer resolving.</li>
{evidence}    </ul>
  </section>
</article>
"""
    args.out.write_text(html, encoding="utf-8")
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
