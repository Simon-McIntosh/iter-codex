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
GATE_REVISION = "6bf164fad0f5e4e6d058b2e00753ae3b7695be05"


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
return events this record names and puts each stage back where it was. The
admissions are never deleted; a return is a compensating event beside them, so
the record of what was charged survives both directions.</p>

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
