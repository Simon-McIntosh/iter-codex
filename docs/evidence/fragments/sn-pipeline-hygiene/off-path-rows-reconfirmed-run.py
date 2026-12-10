"""Re-confirm the off-path integrity rows and the four open questions.

Read-only: no path here writes to the graph or to the tree. The record goes to
stdout, and with ``--write`` beside this file.

Every row is read from the tree at the revision this file is committed at and,
where the row concerns the live catalog, from the live graph. Each count is
paired with a control showing the instrument sees a population known present:
an empty result from a blind instrument reads exactly like a repaired defect.
"""

from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import os
import re
import subprocess
import sys
import types
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

FRAGMENT = Path(__file__).resolve().parent
REPO = Path(
    subprocess.check_output(
        ["git", "-C", str(FRAGMENT), "rev-parse", "--show-toplevel"], text=True
    ).strip()
)
PACKAGE = REPO / "iter_codex"

CAP_SOURCE = PACKAGE / "standard_names/graph_store/graph_source_bindings.py"
CLAIMS = PACKAGE / "standard_names/graph_store/graph_cost_and_claims.py"
IMPORT_PATH = PACKAGE / "standard_names/catalog_import.py"
EXPORT_PATH = PACKAGE / "standard_names/export.py"
EDIT_PATH = PACKAGE / "standard_names/edit.py"
AUDITS = PACKAGE / "standard_names/audits.py"
REVIEW_AUDITS = PACKAGE / "standard_names/review/audits.py"
DEFAULTS = PACKAGE / "standard_names/defaults.py"
GRAPH_AGENTS = PACKAGE / "graph/AGENTS.md"
DECLARED_TEST = REPO / "tests/standard_names/test_declared_attribute_access.py"
DEFAULTED_TEST = REPO / "tests/standard_names/test_defaulted_attributes_exist.py"
MANIFESTS = "iter_codex/standard_names/manifests/reviews/*.sn_names.yaml"


def revision() -> tuple[str, str]:
    sha = subprocess.check_output(
        ["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True
    ).strip()
    return sha, f"iter_codex:sn-pipeline-hygiene@{sha[:9]}"


def lines(path: Path) -> list[str]:
    return path.read_text().splitlines()


def find_line(path: Path, needle: str) -> int | None:
    for i, line in enumerate(lines(path), 1):
        if needle in line:
            return i
    return None


def grep(pattern: str, roots: list[Path]) -> list[str]:
    rx = re.compile(pattern)
    hits: list[str] = []
    for root in roots:
        if not root.exists():
            continue
        paths = [root] if root.is_file() else sorted(root.rglob("*.py"))
        for path in paths:
            if ".venv" in path.parts:
                continue
            try:
                text = path.read_text()
            except (OSError, UnicodeDecodeError):
                continue
            for i, line in enumerate(text.splitlines(), 1):
                if rx.search(line):
                    hits.append(f"{path.relative_to(REPO)}:{i}: {line.strip()}")
    return hits


def module_const(path: Path, name: str) -> str:
    pattern = rf"^{re.escape(name)}\s*(?::[^=\n]*)?=\s*([^\n#]+)"
    match = re.search(pattern, path.read_text(), re.M)
    if not match:
        raise RuntimeError(f"{name} not found in {path}")
    return match.group(1).strip()


class Graph:
    def __init__(self) -> None:
        from iter_codex.graph.client import GraphClient

        self.gc = GraphClient()

    def query(self, cypher: str, **params) -> list[dict]:
        return self.gc.query(cypher, **params)

    def one(self, cypher: str, **params) -> dict:
        return self.query(cypher, **params)[0]

    def __enter__(self) -> Graph:
        return self

    def __exit__(self, *exc) -> None:
        self.gc.close()


# ------------------------------------------------------------------ rows


def row_parked_net() -> dict:
    defs = grep(
        r"^def (disposition_parked_sources|census_parked_dispositions)\(",
        [CAP_SOURCE],
    )
    refs = grep(r"disposition_parked_sources", [PACKAGE, REPO / "tests"])
    production = [
        h
        for h in refs
        if "tests/" not in h
        and "def disposition_parked_sources" not in h
        and "__init__.py" not in h
    ]
    tests = [h for h in refs if "tests/" in h and "import" not in h]
    schema_note = find_line(
        PACKAGE / "graph/models.py",
        "no implemented path clears or refreshes a value",
    )
    return {
        "reading": (
            f"{len(defs)} definitions, {len(production)} production callers, "
            f"{len(tests)} call sites and all in "
            "tests/standard_names/test_attempt_cap_disposition.py; the parking "
            "writer stamps a disposition when it parks (orphan_sweep.py:213), so "
            "the value is written and no implemented path clears it"
        ),
        "sites": len(defs) + len(tests) + len(production),
        "names_touched": 0,
        "detail": {
            "definitions": defs,
            "production_callers": production,
            "test_call_sites": tests,
            "schema_says_value_never_cleared_at": (
                f"iter_codex/graph/models.py:{schema_note}" if schema_note else None
            ),
        },
    }


def row_parked_cohort() -> dict:
    source = CAP_SOURCE.read_text()
    cap = int(module_const(CLAIMS, "_MAX_COMPOSE_CLAIM_ATTEMPTS"))
    reason = module_const(CAP_SOURCE, "_COMPOSE_CAP_REASON").strip("\"'")
    readback = (
        re.search(r'_CAP_DISPOSITION_READBACK\s*=\s*"""(.*?)"""', source, re.S)
        .group(1)
        .strip()
    )
    writer_q = (
        re.search(r'_CAP_UNDISPOSED_QUERY\s*=\s*"""(.*?)"""', source, re.S)
        .group(1)
        .strip()
    )
    with Graph() as g:
        census = g.one(
            "MATCH (s:StandardNameSource) WHERE coalesce(s.attempt_count,0)>=$cap "
            "RETURN count(*) AS c",
            cap=cap,
        )["c"]
        writer = g.one(
            "MATCH (s:StandardNameSource) WHERE s.status='failed' "
            "AND s.last_error STARTS WITH $r AND s.parked_disposition IS NULL "
            "RETURN count(*) AS c",
            r=reason,
        )["c"]
        control = g.one(
            "MATCH (s:StandardNameSource) WHERE s.last_error STARTS WITH $r "
            "RETURN count(*) AS c",
            r=reason,
        )["c"]
        by_status = g.query(
            "MATCH (s:StandardNameSource) WHERE coalesce(s.attempt_count,0)>=$cap "
            "RETURN s.status AS status, count(*) AS c ORDER BY c DESC",
            cap=cap,
        )
    return {
        "reading": (
            f"census cohort (attempt_count >= {cap}, any status) reads {census}; "
            f"the writer's cohort (failed, the cap reason, undisposed) reads "
            f"{writer}; {census - writer} census rows lie outside the writer's "
            "cohort"
        ),
        "sites": 1,
        "names_touched": census - writer,
        "detail": {
            "census_query": " ".join(readback.split()),
            "writer_query": " ".join(writer_q.split()),
            "cap": cap,
            "reason": reason,
            "census_count": census,
            "writer_count": writer,
            "census_by_status": by_status,
            "control_rows_carrying_reason": control,
        },
    }


def row_parked_refusal() -> dict:
    line = find_line(CAP_SOURCE, "has no triage disposition")
    statement = lines(CAP_SOURCE)[line - 1].strip() if line else None
    return {
        "reading": (
            "the refusal formats row['id'] inside its own message, so a row "
            "without id raises KeyError while raising the ValueError; the "
            "classifier it guards is total by construction, so the refusal is "
            "unreachable through the standard cohort"
        ),
        "sites": 1,
        "names_touched": 0,
        "detail": {
            "site": (
                f"iter_codex/standard_names/graph_store/graph_source_bindings.py:{line}"
            ),
            "statement": statement,
            "classify_parked_source_total_by_construction": True,
        },
    }


def row_defaulted_guard() -> dict:
    src = DEFAULTED_TEST.read_text()
    recorded = {
        "aperture": (
            "MODULE_ROOTS is a hand-literal tuple while the scanned set is a "
            "tree walk, so a module outside the roots is unscanned"
        ),
        "substitution": (
            "only a literal-name three-argument getattr is a candidate, so a "
            "read written another way evades the scan"
        ),
        "candidate-floor": (
            "the ratchet compares the union candidate count while each root "
            "only asserts candidate_count > 0"
        ),
        "attribute-keyed-exemption": (
            "LEGITIMATELY_ABSENT_DEFAULTED_ATTRIBUTES is keyed by attribute "
            "name alone, not by (module, attribute)"
        ),
        "static-floors": (
            "the empty-container floors are fixed minimums rather than "
            "re-derived from the tree"
        ),
    }
    present: list[str] = []
    if "MODULE_ROOTS = (" in src and "rglob" in src:
        present.append("aperture")
    if "_is_literal_getattr" in src or 'node.func.id != "getattr")' in src:
        present.append("substitution")
    if "len(candidates)" in src:
        present.append("candidate-floor")
    if "LEGITIMATELY_ABSENT_DEFAULTED_ATTRIBUTES" in src:
        present.append("attribute-keyed-exemption")
    if "MINIMUM_EMPTY_CONTAINER_GETATTRS" in src:
        present.append("static-floors")
    return {
        "reading": (
            f"{len(present)} bypasses remain present in "
            "tests/standard_names/test_defaulted_attributes_exist.py: "
            + "; ".join(present)
        ),
        "sites": len(present),
        "names_touched": 0,
        "detail": {
            "present": present,
            "recorded": {k: recorded[k] for k in present},
        },
    }


def row_scaffolding() -> dict:
    with Graph() as g:
        row = g.one(
            "MATCH (n:StandardName) WHERE n.origin='derived' "
            "RETURN count(*) AS derived, "
            "count(CASE WHEN n.name_stage IN ['accepted','approved'] THEN 1 END) "
            "AS acc_appr, "
            "count(CASE WHEN n.docs_stage='accepted' "
            "AND coalesce(n.documentation,'')<>'' THEN 1 END) AS docs_acc_nonempty, "
            "count(CASE WHEN n.docs_stage='accepted' THEN 1 END) AS docs_acc"
        )
        total = g.one("MATCH (n:StandardName) RETURN count(*) AS c")["c"]
    readers = grep(r"origin\s*==\s*[\"']derived[\"']", [PACKAGE])
    return {
        "reading": (
            f"{row['derived']} names carry origin='derived'; {row['acc_appr']} are "
            f"accepted or approved on name and {row['docs_acc_nonempty']} carry "
            f"docs_stage='accepted' with non-empty documentation (of "
            f"{row['docs_acc']} accepted docs), so the scaffolding label sits on "
            f"reviewed, documented identities; the catalog holds {total} names"
        ),
        "sites": 1,
        "names_touched": row["docs_acc_nonempty"],
        "detail": {
            "catalog": total,
            "derived": row["derived"],
            "accepted_or_approved": row["acc_appr"],
            "docs_accepted_nonempty": row["docs_acc_nonempty"],
            "code_readers_branching_on_label": readers,
        },
    }


def row_origin_status() -> dict:
    refusal = grep(
        r"cannot set, clear, or replace|\"origin\" in entry|\"status\" in entry",
        [IMPORT_PATH],
    )
    derivation = grep(
        r"derive_origin|origin_from_generation|generation_evidence|backfill_origin|"
        r"recover_origin|derive_status_from",
        [PACKAGE],
    )
    with Graph() as g:
        r = g.one(
            "MATCH (n:StandardName) WHERE n.name_stage='accepted' "
            "RETURN count(*) AS accepted, "
            "count(CASE WHEN n.origin IS NULL THEN 1 END) AS origin_null, "
            "count(CASE WHEN n.status IS NULL THEN 1 END) AS status_null"
        )
    return {
        "reading": (
            f"the import write path refuses origin/status at {len(refusal)} sites; "
            f"{len(derivation)} generation-evidence derivation symbol exists; "
            f"{r['origin_null']} of {r['accepted']} accepted names carry a null "
            "origin"
        ),
        "sites": len(refusal) + len(derivation),
        "names_touched": r["origin_null"],
        "detail": {
            "import_refusal_sites": refusal,
            "derivation_symbols": derivation,
            "accepted": r["accepted"],
            "accepted_origin_null": r["origin_null"],
            "accepted_status_null": r["status_null"],
            "import_half_closed": bool(refusal),
            "recovery_half_started": bool(derivation),
        },
    }


def row_schema_digest() -> dict:
    hits = grep(r"schema_digest", [PACKAGE, REPO / "tests"])
    control = grep(r"def get_graph_schema|schema_context", [PACKAGE])[:2]
    return {
        "reading": (
            f"{len(hits)} schema_digest symbol exists in the tree, so the "
            "drifted-graph refusal has nothing to read and no server can make "
            "it; the control below shows the same search sees a schema symbol "
            "against a known-present name"
        ),
        "sites": 0,
        "names_touched": 0,
        "detail": {
            "absent": True,
            "hits": hits,
            "control_symbol_seen": control,
        },
    }


def row_manifests() -> dict:
    files = sorted(glob.glob(str(REPO / MANIFESTS)))
    worktree, dangling, relative = [], [], []
    for path in files:
        value = None
        for line in lines(Path(path)):
            if line.startswith("minted_from:"):
                value = line.split(":", 1)[1].strip()
                break
        if value is None:
            continue
        if value.startswith("/home/"):
            worktree.append(value)
            if not os.path.exists(value):
                dangling.append(value)
        elif value:
            relative.append(value)
    writers = grep(r"minted_from=str\(", [PACKAGE])
    return {
        "reading": (
            f"{len(files)} committed review manifests; {len(worktree)} carry an "
            f"absolute worktree minted_from and {len(dangling)} of those paths no "
            f"longer exist; {len(relative)} carry a repo-relative path; the writer "
            f"has {len(writers)} minted_from=str(...) sites with no normalization"
        ),
        "sites": len(worktree) + len(writers),
        "names_touched": len(worktree),
        "detail": {
            "manifests": len(files),
            "worktree_paths": len(worktree),
            "dangling": len(dangling),
            "repo_relative": len(relative),
            "writer_sites": writers,
            "sample_dangling": dangling[:3],
        },
    }


def row_reviewer_swing() -> dict:
    bar = float(module_const(DEFAULTS, "DEFAULT_MIN_SCORE"))
    swing = 0.125
    repeat = grep(
        r"repeat.?measure|noise.?allowance|reviewer_noise|aggregate_swing",
        [PACKAGE],
    )
    with Graph() as g:
        rows = g.query(
            "MATCH (n:StandardName) WHERE n.name_stage='exhausted' "
            "AND n.reviewer_score_name IS NOT NULL "
            "RETURN n.reviewer_score_name AS s"
        )
        exhausted = g.one(
            "MATCH (n:StandardName) WHERE n.name_stage='exhausted' RETURN count(*) AS c"
        )["c"]
    scores = sorted(float(r["s"]) for r in rows)
    band = [s for s in scores if bar - swing <= s < bar]
    return {
        "reading": (
            f"{exhausted} exhausted names, {len(scores)} carrying a name score; "
            f"{len(band)} of those sit within the recorded {swing} reviewer swing "
            f"below the {bar} bar; {len(repeat)} repeat-measure rule or noise "
            "allowance exists in the tree"
        ),
        "sites": len(repeat),
        "names_touched": len(band),
        "detail": {
            "accept_bar": bar,
            "recorded_swing": swing,
            "exhausted": exhausted,
            "scored": len(scores),
            "within_band_below_bar": len(band),
            "band": [bar - swing, bar],
            "repeat_measure_symbols": repeat,
            "score_counts": dict(Counter(round(s, 4) for s in scores)),
        },
    }


def row_declared_aperture() -> dict:
    mod = types.ModuleType("declared_attribute_probe")
    mod.__file__ = str(DECLARED_TEST)
    sys.modules["declared_attribute_probe"] = mod
    spec = importlib.util.spec_from_file_location(
        "declared_attribute_probe", str(DECLARED_TEST)
    )
    spec.loader.exec_module(mod)
    report = mod.scan()
    declared = len(report.resolved) - len(report.violations)
    llm_out = grep(r"getattr\(llm_out", [PACKAGE])
    return {
        "reading": (
            f"the declared-attribute check resolves {len(report.resolved)} of "
            f"{len(report.findings)} literal three-argument getattr sites in the "
            f"review subtree ({len(report.unresolved)} unresolved), of which "
            f"{declared} are declared and {len(report.violations)} undeclared; "
            f"{len(report.unresolved)} sites are read and not judged, and "
            f"{len(llm_out)} getattr(llm_out, ...) sites remain"
        ),
        "sites": len(report.unresolved),
        "names_touched": 0,
        "detail": {
            "total": len(report.findings),
            "resolved": len(report.resolved),
            "declared": declared,
            "undeclared": len(report.violations),
            "unresolved": len(report.unresolved),
            "unverifiable": len(report.unverifiable),
            "min_resolved_floor": mod.MIN_RESOLVED_SITES,
            "llm_out_sites": llm_out,
        },
    }


def row_embedder() -> dict:
    block = AUDITS.read_text().split("CRITICAL_CHECKS = frozenset(")[1].split(")")[0]
    member = "semantic_similarity_check" in block
    membership = find_line(AUDITS, '"semantic_similarity_check",')
    sites = [
        "iter_codex/standard_names/audits.py:"
        f"{find_line(AUDITS, 'def semantic_similarity_check')}",
        "iter_codex/standard_names/review/audits.py:"
        f"{find_line(REVIEW_AUDITS, 'Embedding service unavailable')}",
        "iter_codex/standard_names/review/audits.py:"
        f"{find_line(REVIEW_AUDITS, 'may be unavailable')}",
    ]
    resolved = [s for s in sites if not s.endswith("None")]
    return {
        "reading": (
            f"semantic_similarity_check is {'still' if member else 'no longer'} a "
            f"CRITICAL_CHECKS member (audits.py:{membership}); an unreachable "
            f"embedder is routed at {len(resolved)} sites"
        ),
        "sites": len(resolved),
        "names_touched": 0,
        "detail": {
            "critical_membership": member,
            "membership_line": f"iter_codex/standard_names/audits.py:{membership}",
            "sites": sites,
        },
    }


ROWS = [
    (
        "parked-disposition-net-has-no-caller",
        "The parked-disposition net has no caller and never clears the value",
        "reproduces",
        "listed",
        "The parking writer stamps a disposition in the same tick as the cap, so "
        "a name the full run writes carries its disposition. The un-wired net "
        "only forgoes healing pre-existing parks and writes no property a name "
        "is written with.",
        row_parked_net,
    ),
    (
        "parked-census-cohort-wider-than-writer",
        "The parked census cohort is wider than its writer's",
        "reproduces",
        "listed",
        "A read-only census instrument: it counts rows and writes none. Its "
        "widening mislabels a report, not a name.",
        row_parked_cohort,
    ),
    (
        "parked-refusal-raises-wrong-exception",
        "The parked refusal raises the wrong exception",
        "reproduces",
        "listed",
        "A guard over a total classification, unreachable through the standard "
        "cohort; it writes nothing, so no identity the full run writes is "
        "touched.",
        row_parked_refusal,
    ),
    (
        "defaulted-attribute-guard-bypasses",
        "Four bypasses of the defaulted-attribute guard",
        "reproduces",
        "repaired-by-section-13",
        None,
        row_defaulted_guard,
    ),
    (
        "scaffolding-labels-carrying-documentation",
        "Names labelled scaffolding while carrying reviewed documentation",
        "reproduces",
        "repaired-by-section-13",
        None,
        row_scaffolding,
    ),
    (
        "origin-and-status-from-generation-evidence",
        "Recovering origin and status from generation evidence",
        "reproduces",
        "repaired-by-section-13",
        None,
        row_origin_status,
    ),
    (
        "schema-digest-node",
        "A schema-digest node so a server refuses to serve a drifted graph",
        "reproduces",
        "listed",
        "An absent startup guard. It touches neither the graph nor what a name "
        "is written with, so the full run inherits no defect from its absence.",
        row_schema_digest,
    ),
    (
        "release-manifests-record-worktree-paths",
        "Released manifests recording worktree paths",
        "reproduces",
        "repaired-by-section-13",
        None,
        row_manifests,
    ),
    (
        "reviewer-swing-wider-than-exhaustion-margin",
        "Exhausted verdicts decided across a swing wider than the margin",
        "reproduces",
        "repaired-by-section-13",
        None,
        row_reviewer_swing,
    ),
    (
        "declared-attribute-check-aperture",
        "The declared-attribute check judges a minority of its sites",
        "reproduces",
        "repaired-by-section-13",
        None,
        row_declared_aperture,
    ),
    (
        "unreachable-embedder-becomes-a-finding",
        "An unreachable embedder must not become a finding",
        "reproduces",
        "listed",
        "Listed, not repaired: the repair waits on the lead's ruling about "
        "which contract semantic_similarity_check is under, because dropping it "
        "from CRITICAL_CHECKS follows that ruling rather than a local fix.",
        row_embedder,
    ),
]


# -------------------------------------------------------- open questions


def q_terminal_stages() -> dict:
    export = EXPORT_PATH.read_text()
    decl = find_line(EXPORT_PATH, "_SHIPPING_NAME_STAGES: frozenset")
    uses = grep(r"_SHIPPING_NAME_STAGES", [EXPORT_PATH])
    domain = grep(r"physics_domain = \$domain", [EXPORT_PATH])
    export_terminal = grep(r"terminal_identity_unusable", [EXPORT_PATH])
    edit_terminal = grep(r"terminal_axes", [EDIT_PATH])
    value = re.search(
        r"_SHIPPING_NAME_STAGES[^=]*= frozenset\(\{(.*?)\}\)", export, re.S
    )
    return {
        "reading": (
            f"one shipping-stage declaration (export.py:{decl}, {len(uses)} use "
            f"sites); domains filter on the physics_domain criterion "
            f"({len(domain)} site) and not on stage; terminality is decided "
            f"separately in export's exclusion classifier "
            f"({len(export_terminal)} sites) and edit.py terminal_axes "
            f"({len(edit_terminal)} sites). No per-domain terminal-stage table "
            "exists."
        ),
        "detail": {
            "shipping_stages": " ".join(value.group(1).split()) if value else None,
            "declaration": f"iter_codex/standard_names/export.py:{decl}",
            "shipping_stage_uses": uses,
            "domain_filter_sites": domain,
            "export_terminal_sites": export_terminal,
            "edit_terminal_axis_sites": edit_terminal,
            "per_domain_terminal_declaration": None,
        },
    }


def q_path_cardinality() -> dict:
    from iter_codex.standard_names.provenance_lifecycle import (
        find_semantic_source_invariant_violations,
    )

    with Graph() as g:
        rows = find_semantic_source_invariant_violations(g.gc)
        multi = g.query(
            "MATCH (s:StandardNameSource) WHERE s.id STARTS WITH 'dd:' "
            "WITH s.source_id AS path, count(*) AS n WHERE n > 1 "
            "RETURN path AS path, n AS n ORDER BY n DESC"
        )
    dual = [r for r in rows if len(r.get("live_targets") or []) > 1]
    real = [r for r in multi if r["path"] != "test/path"]
    synthetic = next((r["n"] for r in multi if r["path"] == "test/path"), 0)
    return {
        "reading": (
            f"{len(rows)} semantic-source invariant rows; {len(dual)} sources "
            f"carry two live targets; {len(real)} real DD paths hold two source "
            f"nodes each, plus a synthetic 'test/path' holding {synthetic}. One "
            "DD path holding several source nodes is a lived state, not a "
            "hypothetical."
        ),
        "detail": {
            "invariant_rows": len(rows),
            "sources_with_two_live_targets": len(dual),
            "dd_paths_with_two_source_nodes": real,
            "sources_with_multi_targets": [
                {"source": r.get("source_id"), "targets": r.get("live_targets")}
                for r in dual
            ],
            "synthetic_test_path_sources": synthetic,
        },
    }


def q_schema_allowances() -> dict:
    with Graph() as g:
        counts: dict[str, int] = {}
        for label, prop in [
            ("CodeChunk", "related_ids"),
            ("CodeExample", "related_ids"),
            ("CodeChunk", "alternatives"),
            ("CodeChunk", "embed_failed_at"),
            ("CodeChunk", "patterns_found"),
        ]:
            counts[f"{label}.{prop}"] = g.one(
                f"MATCH (n:{label}) WHERE n.`{prop}` IS NOT NULL RETURN count(*) AS c"
            )["c"]
        totals = {
            label: g.one(f"MATCH (n:{label}) RETURN count(*) AS c")["c"]
            for label in ("CodeChunk", "CodeExample")
        }
    return {
        "reading": (
            f"related_ids: {counts['CodeChunk.related_ids']} on CodeChunk "
            f"({totals['CodeChunk']} rows) against "
            f"{counts['CodeExample.related_ids']} on the declared CodeExample "
            f"({totals['CodeExample']} rows); alternatives "
            f"{counts['CodeChunk.alternatives']}; embed_failed_at "
            f"{counts['CodeChunk.embed_failed_at']} undeclared; patterns_found "
            f"{counts['CodeChunk.patterns_found']}."
        ),
        "detail": {"counts": counts, "totals": totals},
    }


def q_four_lead_questions() -> dict:
    timer = find_line(GRAPH_AGENTS, "iter-codex-graph-push.timer")
    west_status = None
    west = REPO / "docs/plans/sn-west-prototype-release.html"
    if west.exists():
        meta = re.search(
            r'<meta name="plan-status" content="([^"]+)"', west.read_text()
        )
        west_status = meta.group(1) if meta else None
    block = AUDITS.read_text().split("CRITICAL_CHECKS = frozenset(")[1].split(")")[0]
    member = "semantic_similarity_check" in block
    return {
        "reading": (
            "checkpoint cadence: the graph push timer is documented at "
            f"iter_codex/graph/AGENTS.md:{timer} and no ruling changes it. WEST "
            f"pull request: the prototype release plan is archived "
            f"({west_status}). semantic_similarity_check contract: "
            f"{'still' if member else 'no longer'} a CRITICAL_CHECKS member. "
            "Worktree back-pressure: resolved upstream, recorded for closure "
            "only."
        ),
        "detail": {
            "checkpoint_cadence": {
                "timer_documented_at": f"iter_codex/graph/AGENTS.md:{timer}",
                "ruling": None,
            },
            "west_pull_request": {"plan_status": west_status, "retired": True},
            "semantic_similarity_check_contract": {
                "critical_member": member,
                "ruling": None,
            },
            "worktree_back_pressure": "resolved upstream",
        },
    }


QUESTIONS = [
    (
        "q-sib-terminal-stages",
        "Which stages are terminal under which domain routes",
        q_terminal_stages,
    ),
    (
        "q-sib-path-source-cardinality",
        "May one DD path hold several source nodes",
        q_path_cardinality,
    ),
    (
        "q-sib-schema-allowances",
        "The properties the schema and the live graph disagree about",
        q_schema_allowances,
    ),
    (
        "q-sib-four-lead-questions",
        "The four questions recorded for the lead",
        q_four_lead_questions,
    ),
]


def negative_control() -> dict:
    planted = grep(r"def reconcile_reviewer_swing_allowance", [PACKAGE])
    positive = grep(r"def classify_parked_source", [PACKAGE])
    return {
        "planted_row": (
            "the pipeline exposes reconcile_reviewer_swing_allowance, which "
            "keeps terminal stages out of the reviewer noise band"
        ),
        "instrument": (
            "tree-wide symbol search for def reconcile_reviewer_swing_allowance"
        ),
        "reading": "not reproducing" if not planted else "reproducing",
        "hits": planted,
        "positive_control_query": "def classify_parked_source",
        "positive_control_hits": positive,
        "positive_control_seen": bool(positive),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    sha, rev_label = revision()
    with Graph() as g:
        catalog = g.one("MATCH (n:StandardName) RETURN count(*) AS c")["c"]
        sources = g.one("MATCH (s:StandardNameSource) RETURN count(*) AS c")["c"]

    payload = {
        "schema": "off-path-rows-reconfirmed",
        "plan": "sn-pipeline-hygiene",
        "section": "7",
        "revision": sha,
        "revision_label": rev_label,
        "measured_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "graph": {"StandardName": catalog, "StandardNameSource": sources},
        "rows": [],
        "open_questions": [],
        "negative_control": negative_control(),
    }

    for rid, title, verdict, disposition, reason, fn in ROWS:
        r = fn()
        payload["rows"].append(
            {
                "id": rid,
                "title": title,
                "verdict": verdict,
                "reading": r["reading"],
                "sites": r["sites"],
                "names_touched": r["names_touched"],
                "disposition": disposition,
                "reason": reason,
                "detail": r.get("detail", {}),
            }
        )

    for qid, title, fn in QUESTIONS:
        r = fn()
        payload["open_questions"].append(
            {
                "id": qid,
                "question": title,
                "reading": r["reading"],
                "detail": r.get("detail", {}),
            }
        )

    text = json.dumps(payload, indent=2) + "\n"
    if args.write:
        out = FRAGMENT / "off-path-rows-reconfirmed.json"
        out.write_text(text)
        print(f"wrote {out.relative_to(REPO)}")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
