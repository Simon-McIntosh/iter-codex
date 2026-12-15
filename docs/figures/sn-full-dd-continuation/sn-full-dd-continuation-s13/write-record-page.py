"""Write the evidence page from the record the restore left behind.

The record is the operation's own output, so the page states what it says and
invents nothing: the counts, every name whose attempts were returned, the
names held closed because their attempts did return candidates, the names the
operation would not touch and why, and the pool's own before/after counts.
"""

from __future__ import annotations

import json
import sys
from html import escape
from pathlib import Path

LABELS = {
    "provider_refusal": "provider refusal",
    "transport_failure": "transport failure",
    "spending_ceiling": "spending ceiling",
}

# The revisions the gate logs name on their first line: the arm run against the
# unchanged code, and the arm run at the commit that delivered the change.
BASE_REVISION = "86e22c0d277aa84bfeb661da016c685d706d5cd3"
GATE_REVISION = "15ca2d7d40efe191fb1346e754e33ad5e20a75d6"

# Read from the graph on 2026-12-15 after this review round; the statements are
# in the page beside the figures so a reader can re-run them.
LEDGER_EVENTS = 1288
LEDGER_NAMES = 530
LEDGER_ENDPOINT_STRINGS = 1060
EXHAUSTED_AFTER = 197
LOCKOUT_REASON_AFTER = 155
CENSUS_PATHS = 44150


def _endings(pools: dict) -> str:
    parts = []
    for pool, entry in pools.items():
        counts = entry.get("unproduced_endings") or {}
        shown = ", ".join(
            f"{counts[key]} {LABELS[key]}" for key in LABELS if counts.get(key)
        )
        parts.append(f"{pool}: {shown or 'none'}")
    return "; ".join(parts)


def _table(names: list[dict]) -> str:
    rows = []
    for name in names:
        pools = name.get("pools") or {}
        charged = sum(int(p.get("charged") or 0) for p in pools.values())
        produced = sum(int(p.get("produced") or 0) for p in pools.values())
        restored = int(name.get("restored") or 0)
        rows.append(
            "<tr>"
            f"<td><code>{escape(name['id'])}</code></td>"
            f"<td>{escape(', '.join(pools))}</td>"
            f"<td>{charged}</td><td>{produced}</td><td>{restored}</td>"
            f"<td>{escape(_endings(pools))}</td>"
            "</tr>"
        )
    return (
        "<table><thead><tr><th>name</th><th>pool</th><th>charged</th>"
        "<th>produced</th><th>restored</th><th>endings seen</th></tr></thead>"
        "<tbody>" + "".join(rows) + "</tbody></table>"
    )


def _list(entries: list[dict], field: str = "produced") -> str:
    items = []
    for entry in entries:
        produced = int(entry.get(field) or 0)
        pools = entry.get("pools") or {}
        detail = _endings(pools)
        items.append(
            f"<li><code>{escape(entry['id'])}</code> — {produced} produced; "
            f"{escape(detail) or escape(entry.get('reason') or '')}</li>"
        )
    return "<ul>" + "".join(items) + "</ul>"


def _checks(path: str | None) -> str:
    if not path:
        return ""
    rows = json.loads(Path(path).read_text())["checks"]
    body = "".join(
        f"<tr><td>{escape(name)}</td><td>{escape(result)}</td></tr>"
        for name, result in rows
    )
    return (
        "<h3>Checks</h3><table><thead><tr><th>measure</th><th>result</th></tr>"
        f"</thead><tbody>{body}</tbody></table>"
    )


def main(
    record_path: str, out_path: str, plan_path: str, checks_path: str | None = None
) -> None:
    record = json.loads(Path(record_path).read_text())
    plan = json.loads(Path(plan_path).read_text())
    before = record.get("docs_pool_claimable_before") or {}
    after = record.get("docs_pool_claimable_after") or before
    endings = {}
    for name in record.get("names") or []:
        for pool in (name.get("pools") or {}).values():
            for key, value in (pool.get("unproduced_endings") or {}).items():
                endings[key] = endings.get(key, 0) + int(value)
    kept = record.get("names_closed_with_produced_attempts") or []
    untouched = record.get("names_ambiguous") or []
    nothing = record.get("names_closed_without_recovery") or []

    html = f"""<section id="sn-full-dd-continuation-s13-landing">
<h3 id="sn-full-dd-continuation-s13-landing-heading">Attempts that returned nothing are given back to the name</h3>

<p id="sn-full-dd-continuation-s13-landing-rule">A documentation attempt is
charged to a name when the name is claimed, before any model runs. Three
endings share one property: nothing came back to review. The provider refused
the call, the transport failed, or the run's spending ceiling stopped the
worker before it called at all. Each still spent an admission against a
ceiling of three attempts per unchanged text, and a name that met the provider
at its cap was closed to every later regeneration although none of its
attempts had produced anything.</p>

<p id="sn-full-dd-continuation-s13-landing-instrument">The pipeline already
records what each attempt got. Every model call writes an attempt event before
it is made and a receipt once the provider answers; a refusal is written by the
provider's own budget check. The window between one admission of a name and
the next therefore holds its own outcome, and the restore reads those windows
rather than the identity text: a rejected candidate is reverted before the next
claim, so the text moves and returns, while a receipt does not.</p>

<p id="sn-full-dd-continuation-s13-landing-record">The committed operation ran
as <code>sn release-unproduced-attempts</code>, first as a dry run whose sha
<code>{escape(record.get("manifest_sha256") or "")}</code> bound the apply, then
applied with the same sha. It wrote {len(record.get("returned_event_ids") or [])}
return events and reset {record.get("stages_reset", 0)} stages. It changed no
stored name, description or documentation text:
<strong>{record.get("text_unchanged", 0)} of {record.get("text_checked", 0)}
names</strong> carry byte-identical text before and after.
<code>{escape(record.get("schema") or "")}</code> is the record's own schema.</p>

<p id="sn-full-dd-continuation-s13-landing-revisions">Every gate ran at a
named revision, written on the first line of its log. The arm that runs the
new tests against the unchanged code is at <code>{BASE_REVISION}</code>; the
arms for the focused tests and the standard-names suite at the delivered head
are at <code>{GATE_REVISION}</code>.</p>

<p id="sn-full-dd-continuation-s13-landing-population">Before the write the
graph held {plan.get("names_exhausted", 0)} names whose documentation stage was
exhausted.
{plan.get("names_scanned", 0)} of them carry admissions from a documentation
generation pool inside the run that closed them.
{plan.get("names_restored", 0)} names were given back
{plan.get("admissions_restored", 0)} admissions, every one of which had
produced nothing. The endings those admissions recorded:
{escape(", ".join(f"{LABELS[key]} {endings.get(key, 0)}" for key in LABELS))}.</p>

<p id="sn-full-dd-continuation-s13-landing-ledger">Three populations are in
play here and only one of them is this operation's name count. This operation
returned <strong>{record.get("admissions_restored", 0)} admissions on
{record.get("names_restored", 0)} names</strong>, and the graph's change ledger
agrees exactly:

<pre><code>MATCH (sn:StandardName)-[:HAS_INTERNAL_CHANGE]-&gt;
      (e:StandardNameChange {{operation:'pool_admission_returned'}})
RETURN count(*) AS events, count(DISTINCT sn.id) AS names,
       count(DISTINCT e.id) AS event_ids</code></pre>

which returns {LEDGER_EVENTS} events, {LEDGER_NAMES} names and {LEDGER_EVENTS}
distinct event ids, every event written at 2026-12-15T06:03:40.798Z. A read
that reports 1060 names is counting endpoint strings rather than names. Each
returned event carries the name in <code>to_name</code> and, as a lineage
handle, the sha256 fingerprint of the text it was charged against in
<code>from_name</code>; the two fields never hold the same string, so

<pre><code>MATCH (sn:StandardName)-[:HAS_INTERNAL_CHANGE]-&gt;
      (e:StandardNameChange {{operation:'pool_admission_returned'}})
WITH collect(DISTINCT sn.id) + collect(DISTINCT e.to_name)
     + collect(DISTINCT e.from_name) AS parts
UNWIND parts AS part
RETURN count(DISTINCT part) AS distinct_strings</code></pre>

returns {LEDGER_ENDPOINT_STRINGS} — {LEDGER_NAMES} names plus {LEDGER_NAMES}
fingerprints. 530 names is the right figure; 1060 counts one fingerprint per
name as a second name.</p>

<p id="sn-full-dd-continuation-s13-landing-691">The 691 names the
documentation repair reported locked out is a different count, taken by that
run: this operation's own scan found {plan.get("names_exhausted", 0)} names with
an exhausted documentation stage, of which {plan.get("names_scanned", 0)}
carried documentation-pool admissions inside the run that closed them
({record.get("names_restored", 0)} restored, {len(kept)} held closed because an
attempt did return a candidate, {len(untouched)} not touched because another
pool parked the stage). I cannot reproduce 691 from the graph or from this
record: the reset cleared the lockout reason from the names it restored and the
record, written before the reset captured prior values, does not hold them. It
is stated here as that run's own count, not as one this record verifies. The
graph now holds {EXHAUSTED_AFTER} exhausted names, {LOCKOUT_REASON_AFTER} of
them carrying the admission-limit lockout reason.</p>

<p id="sn-full-dd-continuation-s13-landing-1727">The 1727 is not a name count
at all. It is the DD path census of 2026-12-10T07:13Z, class
<code>accepted_name_documentation_exhausted</code> — paths bound to an accepted
name whose documentation attempts are exhausted — out of the
{CENSUS_PATHS:,} paths of DD 4.1.1 that the census classifies. One name backs several
paths, so a path count is not comparable with a name count, and the census is
five days older than this restore.</p>

<p id="sn-full-dd-continuation-s13-landing-negative">Held closed, because they
produced candidates: {len(kept)} names, listed below with the number of
attempts that came back. {len(untouched)} names are not touched at all: the
pool that holds their admissions is not the pool that parked the stage, so
returning those admissions would leave the name open at a stage nothing
closed. {len(nothing)} names are exhausted with no recoverable admission
recorded at all.</p>

<h3>Names the documentation pool can claim</h3>
<table><thead><tr><th>pool</th><th>before</th><th>after</th></tr></thead><tbody>
{"".join(f"<tr><td>{escape(pool)}</td><td>{before.get(pool, 0)}</td><td>{after.get(pool, 0)}</td></tr>" for pool in ("generate_docs", "review_docs", "refine_docs"))}
<tr><td><strong>any documentation pool</strong></td><td><strong>{before.get("total", 0)}</strong></td><td><strong>{after.get("total", 0)}</strong></td></tr>
</tbody></table>
<p>Both columns are the pool's own admission query
(<code>pool_admission_where</code> over the three documentation pools), run
before and after the write.</p>

<h3>Undo</h3>
<p><code>sn release-unproduced-attempts --undo &lt;record&gt;</code> deletes the
return events this record names and puts back every property the apply changed:
the documentation stage, the reviewer comments the reset cleared, and the
exhausted edit status the reset nulled, each from the value the record captured
in the same statement that overwrote it. <code>updated_at</code> is not
restored, because no record holds its prior value. A record written before
those values were captured restores the stage alone and leaves the other two
as they are rather than writing nulls over them. The admissions are never
deleted; a return is a compensating event beside them, so the record of what
was charged survives both directions. The round-trip test applies the restore,
asserts the name is left pending with both properties cleared, undoes it, and
asserts the name's stage, reviewer comments and edit status equal what they
were before.</p>

<h3>What the dry run reports</h3>
<p>A dry run writes nothing, so it has one reading of the text and no
comparison to make. The record from a dry run states
<code>text_digests_read</code>, the number of digests it read, and omits
<code>text_unchanged</code> and <code>text_changed</code>, which only an
applied run can state because only it reads the text again after writing.</p>

<h3>What the writer check read</h3>
<p>Before the write the check ran two aggregate statements — one counting
identity claims and one counting source claims, each returning a single row
with its count and a sample — and read 0 active identities and 0 active
sources, so it did not refuse. It fails closed: an empty result, or a row
without its count, is treated as unknown rather than as no writers, and the
apply refuses on an unknown answer with a message that says the check could
not be read. The documentation pools' own claimable-count query fails the same
way, raising rather than reporting zero. Unit tests cover an empty read, a row
missing its count, and a clean graph.</p>

<h3>Returning an admission from a worker</h3>
<p>Each of the three worker tasks that claims a documentation admission —
generate docs, refine docs, refine names — returns it when the attempt produced
nothing. A test drives each task through a provider refusal with a planted
claim and asserts that no admission remains charged, reading the count with the
same discount rule the charging claim applies, so deleting any one of the three
return calls reddens that task's test. The recorded negative control deletes
the generate-docs call and the arm reports that test failing while the other
twenty pass.</p>

<h3>Names held closed with candidates</h3>
{_list(kept)}

<h3>Names not touched</h3>
{_list(untouched)}

<h3>Every name whose attempts were returned</h3>
{_table(record.get("names") or [])}

<figure>
<img src="/imas-codex/figures/sn-full-dd-continuation/sn-full-dd-continuation-s13/returned-admissions.svg"
 alt="Admissions returned by ending, and the number of names each documentation pool admits before and after.">
<figcaption>Left: the admissions the operation returned, split by the ending
each attempt left behind, against the admissions held closed because their
attempt did return a candidate. Right: the names each documentation pool can
claim, before and after, read from the pool's own admission query. Bar values
are counts of admissions on the left and of names on the right.</figcaption>
</figure>
{_checks(checks_path)}
</section>
"""
    Path(out_path).write_text(html)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main(*sys.argv[1:])
