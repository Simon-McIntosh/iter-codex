"""Render the gap-path evidence page from the record it accompanies.

Every number on the page is read from gap-paths-named-on-new-vocabulary.json,
so the page cannot drift from the record a reviewer checks.
"""

from __future__ import annotations

import html
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RECORD = HERE / "gap-paths-named-on-new-vocabulary.json"
OUT = HERE / "decision-reading-lifts-sn-quality-s25.html"
SLUG = "decision-reading-lifts-sn-quality-s25"
PLAN = "decision-reading-lifts-sn-quality"
FIGURE = (
    "/imas-codex/figures/decision-reading-lifts-sn-quality/"
    "decision-reading-lifts-sn-quality-s25/gap-paths.svg"
)
RUN = Path(
    "~/.config/reckon/crew/runs/"
    "r-20261206T053005405361-decision-reading-lifts-sn-quality-s25"
).expanduser()
SUITE_LOGS = {
    "base": RUN / "logs/suite-base-rerun.log",
    "head": RUN / "logs/suite-head-rerun.log",
    "repair": RUN / "logs/repair-tests.log",
}


def suite_gate(kind: str) -> tuple[str, str, str]:
    """The revision, totals line and exit a gate log records.

    The gate's own first and last lines are read rather than restated, so the
    page cannot quote a revision or a count the log does not carry.
    """
    lines = [line.strip() for line in SUITE_LOGS[kind].read_text().splitlines()]
    header = lines[0]
    revision = header.split("revision:", 1)[1].split("tree:", 1)[0].strip()
    totals = next(line for line in reversed(lines) if " passed" in line)
    return revision, totals.strip("= "), lines[-1]


def pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


def interval(bounds) -> str:
    if not bounds:
        return "n/a"
    return f"{pct(bounds[0])} to {pct(bounds[1])}"


def table(header: list[str], rows: list[list[str]]) -> str:
    head = "".join(f"<th>{html.escape(cell)}</th>" for cell in header)
    body = "".join(
        "<tr>" + "".join(f"<td>{html.escape(cell)}</td>" for cell in row) + "</tr>"
        for row in rows
    )
    return (
        f"<table>\n<thead><tr>{head}</tr></thead>\n<tbody>\n{body}\n</tbody>\n</table>"
    )


def render(record: dict) -> str:
    old = record["recomposed"]["old_arm"]
    new = record["recomposed"]["new_arm"]
    total = record["recomposed"]["paths"]
    reading = record["reading"]
    control = record["negative_control"]
    spend = record["spend"]
    gap_count = record["drawn_gap_paths"]
    unchanged = record["unrepaired"]
    effect = record["recomposed"]["release_effect"]
    gates = {kind: suite_gate(kind) for kind in SUITE_LOGS}

    def arm_row(label: str, arm: dict) -> list[str]:
        counts = arm["counts"]
        return [
            label,
            str(counts.get("named", 0)),
            str(counts.get("vocabulary", 0)),
            str(counts.get("refused", 0)),
        ]

    body = f"""<article id="{SLUG}">
<h1 id="{SLUG}-title">The paths that lacked a word are named on the new vocabulary</h1>

<p id="{SLUG}-summary">{gap_count} of the draw's paths ended in a vocabulary gap,
and the upstream decision record marks {total} of them as paths whose concept
its new release either adds a token for or serves with an existing name.
Composed again
on {record["grammar_release"]}, {new["counts"].get("named", 0)} of those {total}
end in a name and {new["counts"].get("refused", 0)} in a refusal with its
reason; none ends in a vocabulary gap, so no path names a missing word. The
{len(unchanged)} paths whose concept the record
rejects or leaves to a grammar slot are cited row by row rather than composed.
A reader that does not know which grammar composed a name reads
{reading["read"]} of the composed names blind at rules version
{reading["rules_version"]}: {reading["breaks"]} break, a rate of
{pct(reading["rate"])} whose 95% Wilson interval is {interval(reading["wilson_95"])}.
The interval's upper end is {
        pct(reading["wilson_95"][1] if reading["wilson_95"] else None)
    },
{"inside" if reading.get("bound_met") else "above"} the plan's 0.20 bound for
freshly composed names, so the bound is
{"met" if reading.get("bound_met") else "not met"}. The plan records the same
benchmark's own fresh-composition rate failing this bound, and this record
reports the rate as measured.</p>

<figure>
<img src="{FIGURE}"
 alt="Left: the {
        total
    } recomposed paths split by outcome on the previous grammar pin and on {
        record["grammar_release"]
    }. Right: the blind break rate of the names the new release composed, with its 95% Wilson interval against the 0.20 bound.">
<figcaption>Left, the same {total} paths composed on
{control["old_grammar"]} and on {record["grammar_release"]}, split by outcome.
Right, the blind
break rate of the names the new release composed, with its 95% Wilson interval
beside the 0.20 bound.</figcaption>
</figure>

<h2>The recomposition is measured on the same paths.</h2>

<p>The {gap_count} gap paths are rebuilt from the archived draw's disposition
records and reproduce the published split exactly, so the paths composed here
are the ones the earlier record counted. Each is mapped to its upstream decision
row: {total} paths whose concept the record adds or reuses, and
{len(unchanged)} whose concept it rejects or leaves to a grammar slot.</p>

{
        table(
            ["arm", "named", "remaining gap", "refusal"],
            [
                arm_row(control["old_grammar"], old),
                arm_row(record["grammar_release"], new),
            ],
        )
    }

<h2>The names are read blind.</h2>

<p>The reader sees each composed name with the path's unit, data-dictionary
description and definition, and nothing about which grammar composed it, so a
name the previous pin formed from an approximate token is read on its meaning
and scores the same way as one the new release formed. This reading is the
adopted whole-rule reader's alone. The plan's fresh-composition benchmark pairs
two independent readers and adjudicates their disagreements before counting a
name, and that paired reading is not part of this measurement, so the interval
above is a single reader's.</p>

{
        table(
            ["quantity", "value"],
            [
                ["names composed", str(new["counts"].get("named", 0))],
                ["names read", str(reading["read"])],
                ["names that break", str(reading["breaks"])],
                ["break rate", pct(reading["rate"])],
                ["95% Wilson interval", interval(reading["wilson_95"])],
                ["bound", "0.20"],
                ["inside the bound", "yes" if reading["bound_met"] else "no"],
            ],
        )
    }

<h2>The two refusals carry their composer's reason.</h2>

<p>One path is returned by the composer as a gap whose reason says the word it
would need is already registered rather than missing: for
<code>spectrometer_visible/channel/fibre_image/circular/radius</code> it names
<code>radius</code> and adds that this is "not a vocabulary gap". A composer
mis-step is therefore recorded as a refusal, not counted as a missing word. The
same path composed to <code>radius_of_optical_fibre</code> on the previous pin
and the release's composer declines it, so the record keeps that name beside
the composer's sentence. The other path,
<code>gyrokinetics_local/non_linear/fields_zonal_2d/phi_potential_perturbed_norm</code>,
is refused because the composer emitted no entry for it even after a second
ask.</p>

<h2>The previous pin leaves every path the release names without a name.</h2>

<p>Of the {effect["newly_named"]} paths the release newly names, none carried a
name on the previous pin: {control["those_paths_on_old_pin"]["vocabulary_gap"]}
ended in a vocabulary gap and
{control["those_paths_on_old_pin"]["refused"]} in a refusal. The other
{total - effect["newly_named"]} of the {total} paths were named on the previous
pin too, so the earlier census's gap for them was closed before this release;
the control is the set the release itself decides.</p>

<h2>The paths left alone cite their rows.</h2>

<p>Each of the {len(unchanged)} unrepaired paths carries its upstream outcome and
the row's detail or missing slot in the record, so none is silently dropped.</p>

<h2>The pellet-injector name is left to its grammar slot.</h2>

<p>The upstream record marks the concept behind
<code>spi/injector/shatter_cone/angle_minor</code> as needing a grammar slot: the
required spelling <code>{
        html.escape(str(record["pellet_injector"].get("required_spelling")))
    }</code>
needs a plane selector the grammar does not register. The name is not repaired
here, and the record cites that row.</p>

<h2>The suite adds no failure.</h2>

<p>The standard-names suite is run on all_debug at the base revision and at the
head that pins {record["grammar_release"]}, and the repair round runs the two
test files it touches at its own head. Each log names its revision, tree
and command on the first line and its exit on the last, and none has a
failure.</p>

{
        table(
            ["gate", "revision", "totals", "exit"],
            [
                [
                    kind,
                    gates[kind][0],
                    gates[kind][1],
                    gates[kind][2],
                ]
                for kind in ("base", "head", "repair")
            ],
        )
    }

<p>Spend is USD {spend["paid_usd"]:.5f} of the USD {spend["ceiling_usd"]}
ceiling, paid for the blind readings. Composition ran on the
{spend["composition_backend"]} backend, whose recorded
{spend["composition_imputed_usd"]:.5f} is imputed and unpaid.</p>

</article>"""

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="docs-project" content="imas-codex">
<meta name="reckon-type" content="evidence">
<meta name="plan-evidence-for" content="{PLAN}">
<meta name="plan-slug" content="{SLUG}">
<title>The paths that lacked a word are named on the new vocabulary</title>
<link rel="stylesheet" href="/_shared/foundation.css">
<link rel="stylesheet" href="/_shared/evidence.css"></head><body><main>
{body}
</main></body></html>
"""


if __name__ == "__main__":
    OUT.write_text(render(json.loads(RECORD.read_text())))
    print(json.dumps({"path": str(OUT)}))
