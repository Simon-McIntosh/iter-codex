"""Render the DD path-domain review page from the census JSON."""

from __future__ import annotations

import html
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
DATA = HERE / "dd-path-domain-review.json"
OUT = HERE / "dd-path-domain-review.html"
FIG = "/imas-codex/figures/domains-follow-the-physics/domains-follow-the-physics-s2"
NODE = "domains-follow-the-physics-s2"
SECTION = f"{NODE}-review"


def e(text) -> str:
    return html.escape(str(text))


def table(headers: list[str], rows: list[list[str]], table_id: str) -> str:
    head = "".join(f"<th>{e(h)}</th>" for h in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in rows
    )
    return (
        f'<table id="{table_id}"><thead><tr>{head}</tr></thead>'
        f"<tbody>{body}</tbody></table>"
    )


def figure(name: str, alt: str, caption: str, fig_id: str) -> str:
    return (
        f'<figure id="{fig_id}">\n'
        f'  <img src="{FIG}/{name}" alt="{e(alt)}">\n'
        f"  <figcaption>{caption}</figcaption>\n"
        "</figure>"
    )


def main() -> None:
    p = json.loads(DATA.read_text())
    bucket_rows = [
        [
            "<code>none</code>"
            if b["mechanism"] is None
            else f"<code>{e(b['mechanism'])}</code>",
            e(b["kind"]),
            f"{b['paths']:,}",
        ]
        for b in p["mechanism_buckets"]
    ]
    without_rows = [
        [
            "<code>none</code>"
            if r["reason"] is None
            else f"<code>{e(r['reason'])}</code>",
            f"{r['paths']:,}",
        ]
        for r in p["paths_without_domain"]["by_reason"]
    ]
    removed_rows = [
        [f"<code>{e(r['value'])}</code>", f"{r['paths']:,}"]
        for r in p["removed_values"]["values"]
    ]
    agreement_rows = [
        [
            f"<code>{e(a['domain'])}</code>",
            f"{a['paths']:,}",
            f"{a['names']:,}",
            f"{a['path_name_pairs']:,}",
            f"{a['agreeing_pairs']:,}",
            f"{a['agreement_rate']:.3f}",
        ]
        for a in p["domain_agreement"]
    ]
    says_none_rows = [
        [f"<code>{e(r['path'])}</code>", f"<code>{e(r['domain'])}</code>"]
        for r in p["mechanism_says_none"]["paths"]
    ]
    sample_blocks = []
    for group in p["samples"]:
        rows = [
            [f"<code>{e(r['path'])}</code>", e(r["documentation"])]
            for r in group["paths"]
        ]
        sample_blocks.append(
            f"<h4><code>{e(group['domain'])}</code></h4>"
            + table(
                ["path", "documentation"],
                rows,
                f"{NODE}-sample-{group['domain'].replace('_', '-')}",
            )
        )
    checks_rows = []
    for c in p["property_checks"]:
        if "relationship" in c:
            checks_rows.append(
                [f"<code>{e(c['relationship'])}</code>", "—", f"{c['count']:,}"]
            )
        else:
            checks_rows.append(
                [
                    f"<code>{e(c['label'])}.{e(c['property'])}</code>",
                    f"{c['candidates']:,}",
                    f"{c['with_prop']:,}",
                ]
            )
    pos = p["positive_control"]
    nc = p["name_candidates"]
    total = p["paths_with_domain"]
    removed_share = 100 * p["removed_values"]["total_paths"] / total
    bucket_share = {
        b["mechanism"]: 100 * b["paths"] / total for b in p["mechanism_buckets"]
    }
    inherited = bucket_share["inherited_from_parent"]

    page = f"""<section id="{SECTION}">
  <h2>The DD build's path domains, reviewed against the ruling</h2>
  <p>One read-only census of the live graph, seed {p["seed"]}, no graph write. It
  reads each DD path's stored <code>physics_domain</code> and the
  <code>domain_source</code> that records which mechanism set it, the reasons
  paths were left without a domain, the IDS-to-domain table, and every live name
  that sources a path carrying a domain. The census script is
  <code>dd-path-domain-review-run.py</code> beside this page, so the read-backs in
  the following sections re-run the same statements.</p>

  <h3>Positive control and instrument checks</h3>
  <p>The instrument is shown to fire before any absence is reported. Each queried
  property has candidates and a non-zero count of the property, so a zero below is
  a measured zero rather than a misspelt key. The positive control is a removed
  value known to be present before the rerun:
  <code>{pos["value"]}</code> is carried by <strong>{
        pos["count_from_census"]:,}</strong>
  paths in the census statement and by <strong>{
        pos["count_from_independent_statement"]:,}</strong>
  in an independent statement in the same run.</p>
  {
        table(
            ["property / relationship", "candidates", "carrying it"],
            checks_rows,
            f"{NODE}-property-checks",
        )
    }

  <h3>Mechanisms that set a path's domain</h3>
  <p><strong>{total:,}</strong> DD paths carry a physics domain. The
  <code>domain_source</code> values are read from the classifier's own source
  ({", ".join(f"<code>{e(m)}</code>" for m in p["classifier_mechanisms_from_source"])});
  the graph carries no mechanism the code does not write. The buckets below sum
  to the paths carrying a domain in the same run
  (<strong>{p["mechanism_bucket_sum"]:,}</strong>).</p>
  {table(["mechanism", "bucket", "paths"], bucket_rows, f"{NODE}-mechanism-buckets")}
  <p>Two buckets are not assigning mechanisms. <strong>{
        p["mechanism_says_none"]["count"]:,}</strong>
  paths carry a domain although the mechanism recorded for them says they have none
  (<code>none_metadata</code>); they are excluded from every assigning mechanism and
  listed path by path below. A further
  <strong>{
        next(
            b["paths"] for b in p["mechanism_buckets"] if b["mechanism"] is None
        ):,}</strong>
  paths carry a domain with no recorded mechanism at all. Inheritance accounts for
  {inherited:.1f}% of all domain-carrying paths.</p>
  {
        figure(
            "mechanism_buckets.svg",
            "Horizontal bars counting DD paths for each recorded mechanism, with the no-recorded-mechanism and mechanism-says-none buckets highlighted.",
            f"DD paths carrying a physics domain, by the recorded mechanism. {total:,} paths; the two blue bars are the provenance gaps ({next(b['paths'] for b in p['mechanism_buckets'] if b['mechanism'] is None):,} with no recorded mechanism, {p['mechanism_says_none']['count']:,} whose mechanism says none).",
            f"{NODE}-figure-mechanisms",
        )
    }

  <h4>Paths carrying a domain while the mechanism says none</h4>
  <p>Each of these {len(says_none_rows)} paths is counted under no assigning
  mechanism.</p>
  {table(["path", "stored domain"], says_none_rows, f"{NODE}-says-none-paths")}

  <h3>Paths left without a domain, by the reason recorded</h3>
  <p><strong>{p["paths_without_domain"]["total"]:,}</strong> DD paths carry no
  domain. Every one records the same reason, the infrastructure rule that sets the
  domain to null.</p>
  {table(["recorded reason", "paths"], without_rows, f"{NODE}-without-domain")}

  <h3>Paths carrying a value the ruled vocabulary no longer holds</h3>
  <p>The ruled vocabulary holds {p["ruled_vocabulary_size"]} values. <strong>{
        p["removed_values"]["total_paths"]:,}</strong>
  paths ({removed_share:.1f}% of those carrying a domain) carry a removed value, in
  two of the three removed values. <code>plasma_measurement_diagnostics</code> is
  carried by no path. This is the exact set a rerun must move whatever the ruling.</p>
  {table(["removed value", "paths"], removed_rows, f"{NODE}-removed-values")}

  <h3>Names whose domain is an IDS-derived candidate</h3>
  <p>Of <strong>{nc["names_compared"]:,}</strong> live names carrying a domain, the
  candidate set is drawn by <code>candidate_domains</code> from each name's source
  IDSs through <code>ids_domain_map</code> (the IDS-to-domain table), with the
  band umbrellas and <code>general</code> that function adds. The call is
  <code>{e(nc["method"])}</code>, so there is one definition of candidate.</p>
  {
        table(
            ["outcome", "names"],
            [
                ["stored domain is a candidate", f"{nc['domain_is_a_candidate']:,}"],
                [
                    "stored domain matches no candidate",
                    f"{nc['domain_matches_no_candidate']:,}",
                ],
                ["compared", f"{nc['names_compared']:,}"],
            ],
            f"{NODE}-name-candidates",
        )
    }
  <p>The IDS route supplies a candidate for
  {100 * nc["domain_is_a_candidate"] / nc["names_compared"]:.1f}% of these names; the
  other {100 * nc["domain_matches_no_candidate"] / nc["names_compared"]:.1f}% carry a
  domain the IDS table does not offer. The first few that match no candidate, with
  the whole candidate set they were offered:</p>
  {
        table(
            ["name", "stored domain", "candidates offered"],
            [
                [
                    f"<code>{e(u['name'])}</code>",
                    f"<code>{e(u['domain'])}</code>",
                    ", ".join(f"<code>{e(c)}</code>" for c in u["candidates"]),
                ]
                for u in nc["unmatched_sample"][:10]
            ],
            f"{NODE}-unmatched-names",
        )
    }

  <h3>Agreement between a path's domain and the names it sources</h3>
  <p>For each path domain, the table counts the (path, live name) pairs where a
  path with that domain is a name's source path, and the share where the name's
  stored domain is the path's own. Across all domains the figure is
  <strong>{p["agreement_totals"]["agreeing_pairs"]:,} of {
        p["agreement_totals"]["path_name_pairs"]:,}
  pairs ({100 * p["agreement_totals"]["rate"]:.1f}%)</strong>.</p>
  {
        table(
            ["path domain", "paths", "names", "name pairs", "agreeing", "rate"],
            agreement_rows,
            f"{NODE}-domain-agreement",
        )
    }
  {
        figure(
            "domain_agreement.svg",
            "Horizontal bars of the share of sourced names carrying the path's own domain, one bar per path domain, with the all-domain rate marked.",
            f"Share of (path, name) pairs where the name's stored domain equals its source path's domain, by path domain. The dotted line is the all-domain rate, {p['agreement_totals']['rate']:.2f}; blue bars are below {0.25:.2f}.",
            f"{NODE}-figure-agreement",
        )
    }

  <h3>Sample of paths by domain, drawn by the recorded seed</h3>
  <p>Seed <code>{p["seed"]}</code>, up to {p["sample_per_domain"]} paths per domain,
  sampled from the sorted path list with <code>random.Random(f"{{seed}}:{{domain}}")</code>.
  Each path is listed with its Data Dictionary documentation beside its domain, so
  the read can be checked by hand.</p>
  {"".join(sample_blocks)}

  <h3>Recommendation</h3>
  <p><strong>Against a full rerun of the domain step; move only the
  {p["removed_values"]["total_paths"]:,} paths carrying a removed value.</strong></p>
  <p>The vocabulary gap is confined and addressable: {
        p["removed_values"]["total_paths"]:,}
  paths carry <code>core_plasma_physics</code> or <code>computational_workflow</code>,
  and nothing else in the census needs a new classification to satisfy the ruling.
  A full rerun would also re-derive the {inherited:.1f}% of paths whose domain is
  inherited and re-judge the {100 - inherited:.1f}% classified directly, at LLM
  cost, and would rewrite <code>domain_source</code> and
  <code>domain_classified_at</code> on every re-judged path, so this census's
  mechanism buckets would no longer compare like for like afterwards.</p>
  <p>What a full rerun would change: its certain effect on the ruling is the same
  {p["removed_values"]["total_paths"]:,} moves the minimal action performs
  (<code>core_plasma_physics</code> to <code>plasma_state</code>,
  <code>computational_workflow</code> to <code>data_management</code>); it would not
  remove the {p["paths_without_domain"]["total"]:,} no-domain paths, which the same
  infrastructure rule leaves without a domain; and it would not change any name's
  stored domain, which a different write path owns.</p>
  <p>The low path-to-name agreement the census measures
  ({100 * p["agreement_totals"]["rate"]:.1f}%) and the {
        100 * nc["domain_matches_no_candidate"] / nc["names_compared"]:.1f}%
  of names that match no IDS-derived candidate are design facts about how far a
  DD path's domain can carry a name's physics, not classification errors a rerun
  repairs. They argue against treating the path route as the name's domain
  candidate set at all, which is the separation the ruling already makes.</p>
</section>
"""
    OUT.write_text(page)
    print(OUT, len(page))


if __name__ == "__main__":
    sys.exit(main())
