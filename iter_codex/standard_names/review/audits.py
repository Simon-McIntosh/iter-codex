"""Layer 1: Deterministic audits for standard-name review.

Provides embedding preflight, lexical lint, link integrity checks,
and near-duplicate detection — all runnable without LLM access.

This module answers one question and refuses another.  It reports which
deterministic checks fire for the fields a caller supplies; it holds no verdict
state and writes nothing.  Whether a name is *quarantined* is a stored verdict
carrying an observation time, owned by the validation worker
(``iter_codex.standard_names.workers.validate_name_candidate``, the single
writer of ``validation_status`` / ``validation_issues`` / ``validated_at``).
The two questions differ in width: the worker additionally reads the ISN layer
summary, grammar ambiguity, pydantic validity and retry exhaustion, so a clean
audit report is not evidence that a name is not quarantined.
"""

from __future__ import annotations

import hashlib
import logging
from collections import defaultdict
from collections.abc import Collection
from typing import Any, NoReturn

from pydantic import BaseModel, Field

from iter_codex.standard_names.domain_priority import domain_key
from iter_codex.standard_names.duplicate_detection import (
    DETECTION,
    configuration_fingerprint,
)

logger = logging.getLogger(__name__)

AUDIT_WALK_QUESTION = (
    "Which deterministic checks fire for the fields the caller supplied?"
)
QUARANTINE_QUESTION = "Is this name quarantined?"
QUARANTINE_AUTHORITY = "iter_codex.standard_names.worker_tasks.worker_compose_and_validate.validate_name_candidate"


class QuarantineVerdictNotAnswered(RuntimeError):
    """The audit walk does not decide whether a name is quarantined."""


def answer_quarantine_question(name_id: str) -> NoReturn:
    """Refuse the quarantine question, naming the instrument that answers it.

    The walk reads only the fields a caller hands it, so it cannot see the ISN
    layer summary, grammar ambiguity, pydantic validity or retry exhaustion
    that decide a quarantine.  A bare ``False`` here was never evidence of a
    live name, and returning one silently is how a clean audit report gets read
    as "not quarantined".
    """
    raise QuarantineVerdictNotAnswered(
        f"the audit walk does not answer {QUARANTINE_QUESTION!r} for "
        f"{name_id!r}: it answers {AUDIT_WALK_QUESTION!r}. "
        f"Ask {QUARANTINE_AUTHORITY} for the verdict."
    )


# ---------------------------------------------------------------------------
# Pydantic report models
# ---------------------------------------------------------------------------


class EmbeddingReport(BaseModel):
    """Result of embedding preflight — freshness check and re-embed."""

    total: int = 0
    missing_count: int = 0
    stale_count: int = 0
    refreshed_count: int = 0
    missing_ids: list[str] = Field(default_factory=list)
    stale_ids: list[str] = Field(default_factory=list)


class LintFinding(BaseModel):
    """Single lexical-lint finding."""

    name_id: str
    finding_type: str  # "round_trip_failure", "vocab_gap", "convention_violation"
    detail: str
    severity: str = "warning"  # "warning" or "error"


class LinkFinding(BaseModel):
    """Single link-integrity finding."""

    name_id: str
    finding_type: str  # "unresolved", "dead_link", "missing_reverse"
    target: str
    detail: str


class DuplicateComponent(BaseModel):
    """A connected component of near-duplicate names.

    The component carries the fingerprint of the detection configuration that
    produced it. Settlement refuses a component whose fingerprint is not the
    delivered one, so a configuration cannot enter the catalog by an old path.
    """

    names: list[str]
    max_similarity: float
    pairs: list[tuple[str, str, float]] = Field(default_factory=list)
    configuration: str = Field(default_factory=configuration_fingerprint)


class AuditReport(BaseModel):
    """Combined output of all Layer 1 audits.

    The two question fields travel with every report so a reader holding one
    can tell which question it settles and which it does not, without reading
    this module.
    """

    embedding: EmbeddingReport = Field(default_factory=EmbeddingReport)
    lint_findings: list[LintFinding] = Field(default_factory=list)
    link_findings: list[LinkFinding] = Field(default_factory=list)
    duplicate_components: list[DuplicateComponent] = Field(default_factory=list)
    answers_question: str = AUDIT_WALK_QUESTION
    refuses_question: str = QUARANTINE_QUESTION


# ---------------------------------------------------------------------------
# Content hashing
# ---------------------------------------------------------------------------

_HASH_SCALAR_FIELDS = (
    "id",
    "description",
    "documentation",
    "kind",
    "unit",
)

_HASH_LIST_FIELDS = ("links",)

_HASH_GRAMMAR_FIELDS = (
    "physical_base",
    "subject",
    "component",
    "coordinate",
    "position",
    "process",
)


def compute_review_input_hash(name: dict[str, Any]) -> str:
    """Deterministic SHA-256 fingerprint of review-relevant fields.

    Fields are hashed in a fixed order.  ``None`` / missing values become
    the empty string; lists are sorted and joined with ``|``.
    """
    parts: list[str] = []

    # Scalar fields
    for field in _HASH_SCALAR_FIELDS:
        parts.append(str(name.get(field) or ""))

    # Sorted list fields (links)
    for field in _HASH_LIST_FIELDS:
        val = name.get(field)
        parts.append("|".join(sorted(val)) if val else "")

    # Grammar fields
    for field in _HASH_GRAMMAR_FIELDS:
        parts.append(str(name.get(field) or ""))

    # COCOS transformation type
    parts.append(str(name.get("cocos_transformation_type") or ""))

    # source_paths (sorted)
    source_paths = name.get("source_paths")
    parts.append("|".join(sorted(source_paths)) if source_paths else "")

    payload = "\n".join(parts).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


# ---------------------------------------------------------------------------
# 1. Embedding preflight
# ---------------------------------------------------------------------------


def run_embedding_preflight(names: list[dict[str, Any]]) -> EmbeddingReport:
    """Check embedding freshness, re-embed missing/stale entries.

    Compares each name's current ``review_input_hash`` against a freshly
    computed one and checks for missing embeddings.  Re-embeds in batch
    and persists updated embeddings + hashes to the graph.
    """
    report = EmbeddingReport(total=len(names))
    if not names:
        return report

    needs_embed: list[dict[str, Any]] = []

    for name in names:
        name_id = name.get("id", "")
        current_hash = compute_review_input_hash(name)
        stored_hash = name.get("review_input_hash")
        embedding = name.get("embedding")

        is_missing = embedding is None or (
            isinstance(embedding, list) and len(embedding) == 0
        )
        is_stale = stored_hash != current_hash

        if is_missing:
            report.missing_count += 1
            report.missing_ids.append(name_id)
            needs_embed.append(
                {
                    "id": name_id,
                    "description": name.get("description"),
                    "_hash": current_hash,
                }
            )
        elif is_stale:
            report.stale_count += 1
            report.stale_ids.append(name_id)
            needs_embed.append(
                {
                    "id": name_id,
                    "description": name.get("description"),
                    "_hash": current_hash,
                }
            )

    if not needs_embed:
        return report

    # Attempt batch re-embedding and graph persistence
    try:
        from iter_codex.embeddings.description import embed_descriptions_batch
        from iter_codex.graph.client import GraphClient

        embed_descriptions_batch(
            needs_embed, text_field="description", embedding_field="embedding"
        )

        embedded_items = [
            item for item in needs_embed if item.get("embedding") is not None
        ]
        if embedded_items:
            with GraphClient() as gc:
                gc.query(
                    """
                    UNWIND $batch AS b
                    MATCH (sn:StandardName {id: b.id})
                    SET sn.embedding = b.embedding,
                        sn.review_input_hash = b.hash,
                        sn.embedded_at = datetime(),
                        sn.updated_at = datetime()
                    """,
                    batch=[
                        {
                            "id": item["id"],
                            "embedding": item["embedding"],
                            "hash": item["_hash"],
                        }
                        for item in embedded_items
                    ],
                )

        report.refreshed_count = len(embedded_items)
        logger.info(
            "Embedding preflight: refreshed %d (%d missing, %d stale)",
            report.refreshed_count,
            report.missing_count,
            report.stale_count,
        )
    except Exception:
        logger.warning(
            "Embedding service unavailable — skipping re-embed (%d missing, %d stale)",
            report.missing_count,
            report.stale_count,
            exc_info=True,
        )

    return report


# ---------------------------------------------------------------------------
# 2. Lexical lint
# ---------------------------------------------------------------------------

# Processing verbs that indicate derived / transformed quantities
_PROCESSING_SUFFIXES = (
    "_reconstructed",
    "_measured",
    "_computed",
    "_simulated",
    "_estimated",
    "_interpolated",
    "_extrapolated",
    "_smoothed",
    "_averaged",
    "_filtered",
    "_normalised",
    "_normalized",
)


def run_lexical_lint(names: list[dict[str, Any]]) -> list[LintFinding]:
    """Run deterministic grammar and convention checks.

    Uses ``imas_standard_names`` for parse/compose round-trip when available.
    Falls back to lightweight heuristic checks otherwise.
    """
    findings: list[LintFinding] = []

    # Attempt ISN import for round-trip checks
    isn_available = False
    parse_fn = None
    compose_fn = None
    try:
        from imas_standard_names import compose_standard_name, parse_standard_name

        parse_fn = parse_standard_name
        compose_fn = compose_standard_name
        isn_available = True
    except ImportError:
        logger.debug("imas_standard_names not available — skipping round-trip checks")

    # --- Per-name checks ---
    domain_positions: dict[str, set[str]] = defaultdict(set)

    for name in names:
        name_id = name.get("id", "")

        # 1. Grammar round-trip (ISN only)
        if isn_available and parse_fn and compose_fn:
            try:
                parsed = parse_fn(name_id)
                recomposed = compose_fn(parsed)
                if recomposed != name_id:
                    findings.append(
                        LintFinding(
                            name_id=name_id,
                            finding_type="round_trip_failure",
                            detail=f"Round-trip mismatch: '{name_id}' → parse → compose → '{recomposed}'",
                            severity="error",
                        )
                    )
            except Exception as exc:
                findings.append(
                    LintFinding(
                        name_id=name_id,
                        finding_type="round_trip_failure",
                        detail=f"Parse failed: {exc}",
                        severity="error",
                    )
                )

        # 2. Collect position forms per physics_domain for cross-name analysis
        physics_domain = domain_key(name.get("physics_domain"), fallback="")
        position = name.get("position") or ""
        if physics_domain and position:
            domain_positions[physics_domain].add(position)

        # 3. Processing verb detection
        for suffix in _PROCESSING_SUFFIXES:
            if name_id.endswith(suffix):
                findings.append(
                    LintFinding(
                        name_id=name_id,
                        finding_type="convention_violation",
                        detail=(
                            f"Name ends with processing verb '{suffix.lstrip('_')}'. "
                            "Consider whether a method-agnostic name is more appropriate."
                        ),
                        severity="warning",
                    )
                )
                break  # One suffix match is enough per name

    # --- Cross-name pattern detection ---
    # Detect mixed position forms within the same domain
    _POSITION_GROUPS = {
        "axis": {"at_magnetic_axis", "on_axis", "magnetic_axis"},
        "boundary": {"at_boundary", "on_boundary", "at_separatrix"},
        "midplane": {
            "at_midplane",
            "midplane_low_field_side",
            "midplane_high_field_side",
        },
    }

    for domain, positions in domain_positions.items():
        for group_name, group_variants in _POSITION_GROUPS.items():
            found = positions & group_variants
            if len(found) > 1:
                findings.append(
                    LintFinding(
                        name_id=f"[domain:{domain}]",
                        finding_type="convention_violation",
                        detail=(
                            f"Mixed {group_name} position forms in domain '{domain}': "
                            f"{sorted(found)}. Consider standardising to one form."
                        ),
                        severity="warning",
                    )
                )

    return findings


# ---------------------------------------------------------------------------
# 3. Link integrity
# ---------------------------------------------------------------------------


def run_link_integrity(
    names: list[dict[str, Any]],
    *,
    known_ids: Collection[str] | None = None,
) -> list[LinkFinding]:
    """Check link resolution status and cross-reference consistency.

    Operates purely in-memory from the provided name catalog.

    *known_ids* is the set of name ids the graph holds. A link whose target is
    absent from it is dead. When *known_ids* is ``None`` the ids of *names*
    are used instead, so a caller that passes the whole catalog keeps the
    previous behaviour; a caller reporting over a scope narrower than the
    catalog passes the graph-wide set so a link to a name outside the scope is
    not counted as dead. *names* alone remains the scope of the missing-reverse
    scope and the reverse-link index.
    """
    findings: list[LinkFinding] = []

    # The scoped set scopes what is reported; the known set decides deadness.
    scope_ids = {name.get("id", "") for name in names}
    all_ids = scope_ids if known_ids is None else set(known_ids)

    # Build reverse-link index: target → set of sources that link to it
    reverse_links: dict[str, set[str]] = defaultdict(set)
    for name in names:
        name_id = name.get("id", "")
        for link in name.get("links") or []:
            # Strip known prefixes (name:, dd:, etc.) to get bare target
            target = _strip_link_prefix(link)
            reverse_links[target].add(name_id)

    for name in names:
        name_id = name.get("id", "")
        link_status = name.get("link_status")
        links = name.get("links") or []

        # Check link_status field
        if link_status == "unresolved":
            findings.append(
                LinkFinding(
                    name_id=name_id,
                    finding_type="unresolved",
                    target="",
                    detail="Name has unresolved link status (dd: prefixed links pending resolution).",
                )
            )

        for raw_link in links:
            target = _strip_link_prefix(raw_link)

            # Dead link: target not in catalog
            if target and target not in all_ids:
                findings.append(
                    LinkFinding(
                        name_id=name_id,
                        finding_type="dead_link",
                        target=target,
                        detail=f"Link target '{target}' not found in catalog.",
                    )
                )

            # Missing reverse: A→B exists but B→A does not. The reverse index
            # and this test stay on the scoped set: a target outside the scope
            # is not reported on, so it cannot be reported as non-reciprocal.
            if target and target in scope_ids:
                target_linkers = reverse_links.get(name_id, set())
                if target not in target_linkers:
                    findings.append(
                        LinkFinding(
                            name_id=name_id,
                            finding_type="missing_reverse",
                            target=target,
                            detail=(
                                f"'{name_id}' links to '{target}', "
                                f"but '{target}' does not link back."
                            ),
                        )
                    )

    return findings


def _strip_link_prefix(link: str) -> str:
    """Remove known link prefixes (``name:``, ``dd:``, ``http(s)://``) to get bare ID."""
    if link.startswith(("http://", "https://")):
        return ""  # External URLs are not checked for existence
    for prefix in ("name:", "dd:"):
        if link.startswith(prefix):
            return link[len(prefix) :]
    return link


# ---------------------------------------------------------------------------
# 4. Duplicate detection
# ---------------------------------------------------------------------------


class UnionFind:
    """Simple union-find (disjoint set) for connected-component grouping."""

    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        if x not in self.parent:
            self.parent[x] = x
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]  # path halving
            x = self.parent[x]
        return x

    def union(self, x: str, y: str) -> None:
        px, py = self.find(x), self.find(y)
        if px != py:
            self.parent[px] = py


def _tokenize_snake(name_id: str) -> set[str]:
    """Split a snake_case name into a set of lowercase tokens."""
    return set(name_id.split("_")) - {""}


def _token_overlap(a: set[str], b: set[str]) -> float:
    """Jaccard-like overlap ratio: |intersection| / |union|."""
    if not a and not b:
        return 0.0
    return len(a & b) / len(a | b)


def run_duplicate_detection(names: list[dict[str, Any]]) -> list[DuplicateComponent]:
    """Multi-pass near-duplicate detection using blocking + similarity.

    Uses embedding-based semantic search when available, with lexical
    token-overlap as fallback. The candidate gates are the delivered detection
    configuration's; candidates are confirmed by
    :func:`duplicate_detection.classify_components` before a caller acts on
    them, so a component is not itself a verdict.
    """
    if len(names) < 2:
        return []

    # --- Build blocking keys ---
    # Each block maps a blocking key → list of name dicts
    blocks: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for name in names:
        unit = name.get("unit") or ""
        kind = name.get("kind") or ""

        # Pass 1: (unit, kind, physics_domain)
        physics_domain = domain_key(name.get("physics_domain"), fallback="")
        if unit or kind or physics_domain:
            key1 = f"ukd:{unit}|{kind}|{physics_domain}"
            blocks[key1].append(name)

        # Pass 2: (unit, kind, physical_base) — when physical_base present
        physical_base = name.get("physical_base")
        if physical_base:
            key2 = f"ukp:{unit}|{kind}|{physical_base}"
            blocks[key2].append(name)

        # Pass 3: (unit, kind, geometric_base) — when present
        geometric_base = name.get("geometric_base")
        if geometric_base:
            key3 = f"ukg:{unit}|{kind}|{geometric_base}"
            blocks[key3].append(name)

        # Fallback: metadata-poor names (all blocking keys None)
        if (
            not unit
            and not kind
            and not physics_domain
            and not physical_base
            and not geometric_base
        ):
            blocks["_fallback"].append(name)

    # --- Semantic search helper (may be unavailable) ---
    semantic_available = False
    search_fn = None
    try:
        from iter_codex.standard_names.search import search_standard_names_vector

        # Quick probe — don't fail if graph is down
        search_fn = search_standard_names_vector
        semantic_available = True
    except ImportError:
        logger.debug(
            "search_standard_names_vector not importable — "
            "lexical-only duplicate detection"
        )

    # --- Candidate pair discovery ---
    # pairs: set of (min_id, max_id, similarity)
    candidate_pairs: dict[tuple[str, str], float] = {}

    # Pre-tokenize all names for lexical comparison
    name_tokens: dict[str, set[str]] = {}
    for name in names:
        nid = name.get("id", "")
        name_tokens[nid] = _tokenize_snake(nid)

    # Process each block
    for _block_key, block_names in blocks.items():
        if len(block_names) < 2:
            continue

        block_ids = {n.get("id", "") for n in block_names}

        for name in block_names:
            nid = name.get("id", "")
            desc = name.get("description") or ""

            # Semantic similarity search (within block)
            if semantic_available and search_fn and desc:
                try:
                    results = search_fn(desc, k=5)
                    for r in results:
                        rid = r.get("id", "")
                        score = r.get("score", 0.0)
                        if (
                            rid != nid
                            and rid in block_ids
                            and score >= DETECTION.cosine_gate
                        ):
                            pair = (min(nid, rid), max(nid, rid))
                            candidate_pairs[pair] = max(
                                candidate_pairs.get(pair, 0.0), score
                            )
                except Exception:
                    logger.debug("Semantic search failed for '%s'", nid, exc_info=True)

            # Lexical token overlap (within block)
            tokens_a = name_tokens.get(nid, set())
            for other in block_names:
                oid = other.get("id", "")
                if oid <= nid:  # avoid self and duplicate pairs
                    continue
                tokens_b = name_tokens.get(oid, set())
                overlap = _token_overlap(tokens_a, tokens_b)
                if overlap >= DETECTION.lexical_gate:
                    pair = (min(nid, oid), max(nid, oid))
                    candidate_pairs[pair] = max(candidate_pairs.get(pair, 0.0), overlap)

    if not candidate_pairs:
        return []

    # --- Union-Find to get connected components ---
    uf = UnionFind()
    for (a, b), _sim in candidate_pairs.items():
        uf.union(a, b)

    # Group by component root
    components: dict[str, list[str]] = defaultdict(list)
    all_involved = {n for pair in candidate_pairs for n in pair}
    for name_id in sorted(all_involved):
        root = uf.find(name_id)
        components[root].append(name_id)

    # Build output
    results: list[DuplicateComponent] = []
    for _root, members in sorted(components.items()):
        if len(members) < 2:
            continue

        # Collect pairs within this component
        member_set = set(members)
        comp_pairs: list[tuple[str, str, float]] = []
        max_sim = 0.0
        for (a, b), sim in candidate_pairs.items():
            if a in member_set and b in member_set:
                comp_pairs.append((a, b, round(sim, 4)))
                max_sim = max(max_sim, sim)

        results.append(
            DuplicateComponent(
                names=sorted(members),
                max_similarity=round(max_sim, 4),
                pairs=comp_pairs,
            )
        )

    return results


# ---------------------------------------------------------------------------
# 5. Orchestrator
# ---------------------------------------------------------------------------


def run_house_style_checks(names: list[dict[str, Any]]) -> list[LintFinding]:
    """Emit the registry conformance findings for each name.

    Each finding joins the ``convention_violation`` family beside the lexical
    lint's, so a reviewer reads one finding type, and names the registry entry
    it came from. Selection and matching are deterministic and model-free; a
    name the grammar cannot parse is skipped rather than guessed at.
    """

    from imas_standard_names.grammar.terms import load_conventions, select_conventions

    from iter_codex.standard_names.docs_gates import conformance_findings

    registry = load_conventions()
    findings: list[LintFinding] = []
    for name in names:
        name_id = name.get("id", "")
        # Only the selection is guarded: an unparseable name is skipped rather
        # than guessed at. The findings themselves are not, because a check
        # that raises must fail the audit loudly instead of dropping a name
        # from it.
        try:
            select_conventions(name_id, registry=registry)
        except Exception:
            logger.debug("no registry selection for '%s'", name_id, exc_info=True)
            continue
        # Conformance covers the selected registry wording and the shared
        # parts a definition must state in their stored form, so a departure
        # from either reaches the reviewer as one finding family.
        conformance = conformance_findings(
            name_id,
            description=name.get("description") or "",
            documentation=name.get("documentation") or "",
        )
        for finding in conformance:
            findings.append(
                LintFinding(
                    name_id=name_id,
                    finding_type="convention_violation",
                    detail=(
                        f"{finding.finding_class.value}: {finding.detail} "
                        f"[{finding.registry_entry}]"
                    ),
                    severity="warning",
                )
            )
    return findings


def run_style_policy_checks(names: list[dict[str, Any]]) -> list[LintFinding]:
    """Emit the deterministic house-style findings for each description.

    The detectors read the one versioned house-style file the style reader
    asks its question from, so a rule change reaches the audit and the reader
    together. HS-1 (an opening that talks about the entry instead of stating
    the quantity) and HS-4 (banned prose) have lexical detectors; HS-2 and HS-3
    are semantic and belong to the reader, so they are never reported here.
    """

    from iter_codex.standard_names.prose_policy import style_policy_findings

    findings: list[LintFinding] = []
    for name in names:
        text = "\n\n".join(
            part
            for part in (
                (name.get("description") or "").strip(),
                (name.get("documentation") or "").strip(),
            )
            if part
        )
        if not text:
            continue
        for finding in style_policy_findings(text):
            findings.append(
                LintFinding(
                    name_id=name.get("id", ""),
                    finding_type="house_style",
                    detail=f"{finding.rule}: {finding.detail}",
                    severity="warning",
                )
            )
    return findings


def run_documentation_gate_checks(
    names: list[dict[str, Any]],
) -> list[LintFinding]:
    """Route the deterministic documentation gates into the audit report.

    Each name's own fields supply the physics context a gate reads: its COCOS
    transformation type decides whether a sign-convention paragraph is required,
    and its declared unit anchors the defining-equation gate. A gate lacking the
    field it needs is not evaluable and raises no finding, so absence of
    authority is never reported as a contradiction; each gate that does
    contradict the name raises one finding naming that gate. A name without
    documentation is skipped.
    """

    from iter_codex.standard_names.docs_gates import (
        DocumentationGateOutcome,
        DocumentationPhysicsContext,
        score_documentation,
    )

    findings: list[LintFinding] = []
    for name in names:
        documentation = (name.get("documentation") or "").strip()
        if not documentation:
            continue
        context = DocumentationPhysicsContext(
            declared_unit=name.get("unit") or None,
            cocos_transformation_type=name.get("cocos_transformation_type") or None,
        )
        score = score_documentation(
            documentation,
            physics_context=context,
            documenting_name=name.get("id"),
        )
        for gate, result in score.gate_vector.items():
            if result.outcome is DocumentationGateOutcome.FAIL:
                findings.append(
                    LintFinding(
                        name_id=name.get("id", ""),
                        finding_type=gate,
                        detail=f"{gate}: {result.reason}",
                        severity="error",
                    )
                )
    return findings


def run_lint_checks(names: list[dict[str, Any]]) -> list[LintFinding]:
    """Run the deterministic lint composition over *names*.

    One composition, in one place: the lexical lint, the registry conformance
    checks and the deterministic documentation gates. :func:`run_all_audits`
    calls this after its embedding preflight, and the read-only
    ``sn harmonize --report`` surface calls it directly — that surface cannot
    run :func:`run_all_audits`, whose preflight re-embeds and writes.
    """
    return [
        *run_lexical_lint(names),
        *run_house_style_checks(names),
        *run_documentation_gate_checks(names),
        *run_style_policy_checks(names),
    ]


def run_all_audits(names: list[dict[str, Any]]) -> AuditReport:
    """Run all Layer 1 deterministic audits and return a combined report.

    Execution order:
      1. Embedding preflight (ensures fresh embeddings for duplicate detection)
      2. Lexical lint, the registry conformance checks, and the deterministic
         documentation gates
      3. Link integrity
      4. Duplicate detection
    """
    logger.info("Starting Layer 1 audits on %d standard names", len(names))

    embedding = run_embedding_preflight(names)
    lint_findings = run_lint_checks(names)
    link_findings = run_link_integrity(names)
    duplicate_components = run_duplicate_detection(names)

    report = AuditReport(
        embedding=embedding,
        lint_findings=lint_findings,
        link_findings=link_findings,
        duplicate_components=duplicate_components,
    )

    logger.info(
        "Layer 1 audits complete: %d lint findings, %d link findings, %d duplicate groups",
        len(lint_findings),
        len(link_findings),
        len(duplicate_components),
    )
    return report
