"""DD source: extract standard name candidates from IMAS Data Dictionary paths.

Surfaces rich graph context for each path: authoritative unit from HAS_UNIT,
LLM-enriched descriptions, cluster siblings, coordinates, parent structure,
and keywords. Passes paths through enrichment layer for classification,
primary cluster selection, and global (cluster × unit) batching.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from typing import Any

from iter_codex.core.node_categories import SN_SOURCE_CATEGORIES
from iter_codex.standard_names.sources.base import ExtractionBatch
from iter_codex.standard_names.unit_overrides import resolve_unit

logger = logging.getLogger(__name__)


def _is_unparseable_dd_unit(unit: str) -> bool:
    """Return True if *unit* is a DD-corrupted string that cannot be parsed.

    Catches three failure modes that escape the explicit rule-based override
    engine in ``unit_overrides.yaml``:

    1. Unit strings containing whitespace (e.g. ``"kg m"``).
    2. Unit strings with non-numeric exponents (e.g. ``"m^dimension"``).
    3. Unit tokens not in the SI/pint grammar (e.g. ``"as_parent_level_2"``).

    Uses :func:`iter_codex.units.normalize_unit_symbol` — the same pint-based
    parser backing the rest of the pipeline — so no logic is re-implemented.
    """
    if not unit or not unit.strip():
        return True
    unit = unit.strip()
    # Dimensionless sentinels are valid.
    # NOTE: "mixed" is NOT included — paths with DD unit 'mixed' are
    # non-standard by definition and must be rejected at source extraction
    # (see the unit-eligibility check in ``dd_qualifier.qualify_dd``).
    if unit in ("1", "dimensionless", "-", "none"):
        return False
    # Whitespace separates unit factors without the explicit DD product syntax.
    if re.search(r"\s", unit):
        return True
    # Exponents must be numeric rather than unresolved dimension labels.
    if re.search(r"\^[a-zA-Z]", unit):
        return True
    # The canonical parser catches all remaining invalid unit expressions.
    from iter_codex.units import normalize_unit_symbol

    return normalize_unit_symbol(unit) is None


def _unit_declaration_conflict_reports(
    rows: list[dict], observed_dd_version: str | None
) -> list[dict]:
    """Build evidence when a DD node property contradicts its unit edge."""
    from iter_codex.units.dd_unit_exceptions import canonical_or_none

    reports: list[dict] = []
    seen: set[str] = set()
    for row in rows:
        path = str(row.get("path") or "").strip()
        declared = str(row.get("unit") or "").strip()
        relationship_units = sorted(
            {
                str(unit).strip()
                for unit in row.get("unit_relationships") or []
                if str(unit).strip()
            }
        )
        if len(relationship_units) > 1:
            if path and path not in seen:
                seen.add(path)
                reports.append(
                    {
                        "path": path,
                        "kind": "self_contradiction",
                        "reason": (
                            "The DD node has multiple authoritative HAS_UNIT "
                            "relationships, so no unique unit declaration exists."
                        ),
                        "observed_dd_version": observed_dd_version,
                        "observed_value": declared,
                        "expected_value": ",".join(relationship_units),
                        "evidence_rule": "unit_relationship_is_unique",
                        "reporter": "dd-unit-injection",
                    }
                )
            continue
        related = str(row.get("unit_from_rel") or "").strip()
        if not path or not declared or not related or declared == related:
            continue
        declared_canonical = canonical_or_none(declared)
        related_canonical = canonical_or_none(related)
        if (
            declared_canonical is not None
            and related_canonical is not None
            and declared_canonical == related_canonical
        ):
            continue
        if path in seen:
            continue
        seen.add(path)
        reports.append(
            {
                "path": path,
                "kind": "self_contradiction",
                "reason": (
                    "The DD node unit property contradicts its authoritative "
                    "HAS_UNIT relationship."
                ),
                "observed_dd_version": observed_dd_version,
                "observed_value": declared,
                "expected_value": related,
                "evidence_rule": "unit_equals_expected",
                "reporter": "dd-unit-injection",
            }
        )
    return reports


def _resolve_authoritative_unit_edges(rows: list[dict]) -> None:
    """Normalize unit edges and refuse authority when more than one exists."""
    for row in rows:
        raw_units = row.get("unit_relationships")
        if raw_units is None:
            raw_units = [row.get("unit_from_rel")] if row.get("unit_from_rel") else []
        units = sorted({str(unit).strip() for unit in raw_units if str(unit).strip()})
        row["unit_relationships"] = units
        row["unit_from_rel"] = units[0] if len(units) == 1 else None


def _persist_unit_declaration_conflicts(
    rows: list[dict], observed_dd_version: str | None
) -> int:
    """Persist unit-authority contradictions without blocking extraction."""
    reports = _unit_declaration_conflict_reports(rows, observed_dd_version)
    if not reports:
        return 0
    try:
        from iter_codex.standard_names.dd_gaps import write_dd_gaps

        result = write_dd_gaps(reports)
        return int(result.get("reported", 0))
    except Exception:
        logger.warning(
            "Failed to persist DD unit self-contradiction evidence; extraction "
            "continues unchanged",
            exc_info=True,
        )
        return 0


def _bind_shared_name_bases(rows_by_name: dict[str, list[dict]]) -> list[dict]:
    """Bind settled identities onto the shared name they realize.

    A settled candidate is one the qualifier has been able to identify without
    composing: a time base is the coordinate its sibling data are sampled on,
    and the catalog states that coordinate once. Binding the source to that
    identity is what keeps a single name for it — a source left to composition
    could be given a second name for the same coordinate.

    Returns audit records for the paths the graph refused to bind. A refusal is
    returned rather than raised so one refused base cannot drop the rest, and
    so a base that stays unbound is visible in the source population instead of
    silently missing.
    """
    from iter_codex.standard_names.graph_store.graph_foundation import (
        get_services,
    )

    services = get_services()

    refusals: list[dict] = []
    for name, rows in sorted(rows_by_name.items()):
        paths = [row.get("path") for row in rows if row.get("path")]
        if not paths:
            continue
        refusals.extend(_bind_one_shared_name(name, paths, services))
    return refusals


def _bind_one_shared_name(name: str, paths: list[str], services: Any) -> list[dict]:
    from iter_codex.settings import get_dd_version
    from iter_codex.standard_names.attachment_audit import attach_one_source
    from iter_codex.standard_names.graph_store.graph_foundation import (
        _STABLE_BINDING_NAME_STAGES,
    )
    from iter_codex.standard_names.graph_store.graph_source_bindings import (
        merge_standard_name_sources,
    )

    def _refusals(detail: str) -> list[dict]:
        return [
            {
                "source_type": "dd",
                "source_id": path,
                "skip_reason": "shared_name_binding_refused",
                "skip_reason_detail": detail,
                "description": "",
                "status": "skipped",
            }
            for path in paths
        ]

    with services.GraphClient() as gc:
        target = list(
            gc.query(
                "MATCH (sn:StandardName {id: $name}) RETURN sn.name_stage AS stage",
                name=name,
            )
        )
        if not target:
            return _refusals(f"shared name {name!r} does not exist")
        stage = target[0].get("stage") or ""
        if stage not in _STABLE_BINDING_NAME_STAGES:
            return _refusals(
                f"shared name {name!r} is at name_stage {stage!r} and may not "
                "hold a binding"
            )

        # Only paths with no source node are created here. An existing node is
        # left as it is: attaching replaces its identity, and re-merging it
        # would ask for a DD snapshot the node was never given.
        known = {
            row["id"]
            for row in gc.query(
                "UNWIND $paths AS p MATCH (s:StandardNameSource {id: 'dd:' + p}) "
                "RETURN s.id AS id",
                paths=paths,
            )
        }
        missing = [path for path in paths if f"dd:{path}" not in known]
        if missing:
            merge_standard_name_sources(
                [
                    {
                        "id": f"dd:{path}",
                        "source_type": "dd",
                        "source_id": path,
                        "dd_path": path,
                        "batch_key": path.split("/")[0] if "/" in path else path,
                        "status": "extracted",
                        "description": None,
                    }
                    for path in missing
                ],
                services=services,
                default_dd_version=get_dd_version(),
            )

        bound = {
            row["path"]
            for row in gc.query(
                """
                UNWIND $paths AS p
                MATCH (dd:IMASNode {id: p})-[:HAS_STANDARD_NAME]->(:StandardName {id: $name})
                RETURN dd.id AS path
                """,
                paths=paths,
                name=name,
            )
        }

        refusals: list[dict] = []
        for path in paths:
            if path in bound:
                continue
            result = attach_one_source(
                path,
                name,
                reason=(
                    f"time base: the coordinate its sibling data are sampled on, "
                    f"stated once as {name!r}"
                ),
                gc=gc,
            )
            if result.get("ok"):
                continue
            reason = str(result.get("reason") or "")
            if "already realizes" in reason or result.get("already_projected"):
                continue
            refusals.append(
                {
                    "source_type": "dd",
                    "source_id": path,
                    "skip_reason": "shared_name_binding_refused",
                    "skip_reason_detail": reason,
                    "description": "",
                    "status": "skipped",
                }
            )
        return refusals


def _qualify_sources(
    results: list[dict],
    *,
    source_type: str = "dd",
    write_skipped: bool = True,
) -> list[dict]:
    """Qualify DD paths for standard name generation.

    Replaces the former stacked filter chain (mixed-unit filter,
    skip-by-design, extract-deny) with a single pass through the
    DD source qualifier. Each path is converted to a
    :class:`SourceCandidate` and evaluated by :func:`qualify_dd`.

    Ineligible paths are recorded as ``StandardNameSource`` nodes
    with the qualifier's reason codes for audit traceability.

    Returns the filtered list of kept rows (ineligible ones removed).
    """
    from iter_codex.standard_names.sources.base import SourceCandidate
    from iter_codex.standard_names.sources.dd_qualifier import qualify_dd

    kept: list[dict] = []
    skip_records: list[dict] = []
    shared_bases: dict[str, list[dict]] = {}

    for row in results:
        candidate = SourceCandidate.from_dd_row(row)
        qualification = qualify_dd(candidate)

        if qualification.assigned_name:
            shared_bases.setdefault(qualification.assigned_name, []).append(row)
            continue

        if not qualification.eligible:
            skip_records.append(
                {
                    "source_type": source_type,
                    "source_id": candidate.source_id,
                    "skip_reason": qualification.reason_code,
                    "skip_reason_detail": qualification.reason_detail,
                    "description": candidate.description,
                    "status": qualification.status.value,
                }
            )
            continue
        kept.append(row)

    if shared_bases and write_skipped:
        skip_records.extend(_bind_shared_name_bases(shared_bases))

    if skip_records:
        logger.info(
            "Source qualifier filtered %d paths (%d kept)",
            len(skip_records),
            len(kept),
        )

    if write_skipped and skip_records:
        try:
            from iter_codex.standard_names.graph_store.graph_foundation import (
                get_services,
            )
            from iter_codex.standard_names.graph_store.graph_source_bindings import (
                write_skipped_sources,
            )

            written = write_skipped_sources(skip_records, services=get_services())
            logger.info("Recorded %d disqualified DD sources", written)
        except Exception as exc:  # pragma: no cover
            logger.warning(
                "Failed to write disqualified DD sources to graph: %s (%d records)",
                exc,
                len(skip_records),
            )

    return kept


def _apply_unit_overrides(
    results: list[dict],
    *,
    source_type: str = "dd",
    write_skipped: bool = True,
) -> list[dict]:
    """Apply DD unit overrides/skips in-place to an extraction result set.

    For each row: resolves ``(path, unit)`` through the override engine.
    - Override match: updates ``row['unit']`` to the corrected value and
      records provenance on ``row['_unit_override']``.
    - Skip match: removes the row from the returned list and queues a
      ``StandardNameSource`` skip record.

    After rule-based resolution, a catch-all check validates the effective
    unit via :func:`_is_unparseable_dd_unit`. A unit that fails is set to
    ``None`` and its original text is recorded on ``row['_unit_unresolved']``;
    the row is kept, because a unit the DD leaves to a runtime template or a
    heterogeneous array does not by itself make the path non-nameable.
    Composition states the quantity or records a vocabulary gap.

    When ``write_skipped`` is True and there is at least one skipped row,
    the skip records are persisted via ``graph_ops.write_skipped_sources``.

    Returns the kept rows (rule-based skip matches removed).
    """
    kept: list[dict] = []
    skip_records: list[dict] = []

    for row in results:
        path = row.get("path") or ""
        unit = row.get("unit")
        effective_unit, meta = resolve_unit(path, unit)

        if meta and meta.get("rule") == "skip":
            skip_records.append(
                {
                    "source_type": source_type,
                    "source_id": path,
                    "skip_reason": meta["skip_reason"],
                    "skip_reason_detail": meta["skip_reason_detail"],
                    "description": row.get("description") or "",
                }
            )
            continue

        if meta and meta.get("rule") == "override":
            row["unit"] = effective_unit
            row["_unit_override"] = meta

        # Catch-all: if the (possibly overridden) unit is unparseable, retain the
        # row with the unit unresolved.  This covers DD placeholder units like
        # 'as_parent_level_2', whitespace-containing units, and non-numeric
        # exponents not covered by explicit rules; composition decides whether
        # the quantity can be stated.
        final_unit = (
            row.get("unit") if meta and meta.get("rule") == "override" else unit
        )
        if final_unit and _is_unparseable_dd_unit(final_unit):
            # A path whose unit the DD leaves to a runtime template or a
            # heterogeneous array can still state a physical quantity. Keep the
            # path, record the unresolved unit, and let composition state the
            # quantity or record a vocabulary gap; a unit parse failure alone is
            # not grounds for dropping it.
            row["unit"] = None
            row["_unit_unresolved"] = final_unit
            kept.append(row)
            continue

        kept.append(row)

    if write_skipped and skip_records:
        try:
            from iter_codex.standard_names.graph_store.graph_foundation import (
                get_services,
            )
            from iter_codex.standard_names.graph_store.graph_source_bindings import (
                write_skipped_sources,
            )

            written = write_skipped_sources(skip_records, services=get_services())
            logger.info(
                "Recorded %d skipped DD sources (unit override config)", written
            )
        except Exception as exc:  # pragma: no cover
            # Graph failures shouldn't block extraction itself.
            logger.warning(
                "Failed to write skipped DD sources to graph: %s (%d records)",
                exc,
                len(skip_records),
            )

    return kept


def _apply_typed_dd_resolutions(
    results: list[dict], dd_version: str | None
) -> list[dict]:
    """Attach typed resolution provenance to immutable graph values."""
    from iter_codex.settings import get_dd_version
    from iter_codex.standard_names.dd_resolutions import resolve_dd_rows

    exact_version = dd_version or get_dd_version()
    batch = resolve_dd_rows(results, dd_version=exact_version)
    if batch.refusals:
        logger.warning(
            "Refused %d changed DD fields during extraction: %s",
            len(batch.refusals),
            ", ".join(
                f"{refusal.path}:{refusal.field.value}" for refusal in batch.refusals
            ),
        )
    resolved = []
    for item in batch.resolved:
        row = results[item.row_index]
        row.update(item.context.as_pipeline_item())
        resolved.append(row)
    return resolved


# Enriched extraction query — single Cypher surfacing all context.
# LIMIT is applied on DISTINCT (n, ids) pairs first, then clusters/coords
# are joined.  This guarantees $limit unique paths regardless of how many
# cluster memberships each path has.
_ENRICHED_QUERY_TPL = """
MATCH (n:IMASNode)-[:IN_IDS]->(ids:IDS)
WHERE {where_clause}
WITH DISTINCT n, ids
ORDER BY ids.id, n.id
{limit_clause}
WITH n, ids
OPTIONAL MATCH (n)-[:HAS_UNIT]->(u:Unit)
WITH n, ids, u ORDER BY u.id
WITH n, ids, collect(DISTINCT u.id) AS unit_rels
OPTIONAL MATCH (n)-[:IN_CLUSTER]->(c:IMASSemanticCluster)
OPTIONAL MATCH (n)-[:HAS_PARENT]->(parent:IMASNode)
OPTIONAL MATCH (n)-[:HAS_COORDINATE]->(coord:IMASNode)
OPTIONAL MATCH (coord)-[:HAS_UNIT]->(cu:Unit)
OPTIONAL MATCH (n)-[:HAS_ERROR]->(err:IMASNode)
WITH n, ids, unit_rels, c, parent, coord, cu, collect(DISTINCT err.id) AS error_node_ids
RETURN n.id AS path,
       n.description AS description,
       n.documentation AS documentation,
       n.unit AS unit,
       CASE WHEN size(unit_rels) = 1 THEN head(unit_rels) ELSE null END AS unit_from_rel,
       unit_rels AS unit_relationships,
       n.data_type AS data_type,
       n.node_type AS node_type,
       n.physics_domain AS physics_domain,
       n.keywords AS keywords,
       n.node_category AS node_category,
       n.ndim AS ndim,
       n.lifecycle_status AS lifecycle_status,
       ids.id AS ids_name,
       c.label AS cluster_label,
       c.id AS cluster_id,
       c.description AS cluster_description,
       c.scope AS cluster_scope,
       parent.id AS parent_path,
       parent.description AS parent_description,
       parent.data_type AS parent_type,
       coord.id AS coord_path,
       coord.description AS coord_description,
       cu.id AS coord_unit,
       n.cocos_transformation_type AS cocos_label,
       n.cocos_transformation_expression AS cocos_expression,
       error_node_ids
ORDER BY ids.id, n.id
"""

# Backwards-compat alias for older callers — uses LIMIT clause, no formatting hole.
_ENRICHED_QUERY = _ENRICHED_QUERY_TPL.replace("{limit_clause}", "LIMIT $limit")

# Cluster siblings query — paths sharing the same cluster
_SIBLINGS_QUERY = """
MATCH (c:IMASSemanticCluster)<-[:IN_CLUSTER]-(sibling:IMASNode)
WHERE c.id IN $cluster_ids AND NOT (sibling.id IN $exclude_paths)
WITH c.id AS cluster_id, sibling
OPTIONAL MATCH (sibling)-[:HAS_UNIT]->(su:Unit)
RETURN cluster_id, sibling.id AS sibling_path,
       su.id AS sibling_unit, sibling.description AS sibling_desc
ORDER BY cluster_id, sibling_path
"""

# Breakdown diagnostic queries — grouped counts and random samples for non-dynamic
# node_type buckets (i.e., newly-admitted paths after node_type filter removal).
# Both queries enforce the leaf invariant (data_type NOT IN STRUCTURE/STRUCT_ARRAY)
# so breakdown totals reflect exactly what extraction admits.
_BREAKDOWN_QUERY = """
MATCH (n:IMASNode)-[:IN_IDS]->(ids:IDS)
WHERE n.node_category IN $sn_categories
  AND n.description IS NOT NULL
  AND n.description <> ''
  AND ids.id <> 'core_instant_changes'
  AND NOT (n.data_type IN ['STRUCTURE', 'STRUCT_ARRAY'])
RETURN n.node_type AS node_type, n.node_category AS node_category,
       n.data_type AS data_type, count(*) AS cnt
ORDER BY node_type, node_category, data_type
"""

_BREAKDOWN_SAMPLES_QUERY = """
MATCH (n:IMASNode)-[:IN_IDS]->(ids:IDS)
WHERE n.node_category IN $sn_categories
  AND n.description IS NOT NULL
  AND n.description <> ''
  AND ids.id <> 'core_instant_changes'
  AND NOT (n.data_type IN ['STRUCTURE', 'STRUCT_ARRAY'])
  AND (n.node_type IS NULL OR NOT n.node_type IN ['dynamic'])
RETURN n.node_type AS node_type, n.node_category AS node_category, n.id AS path
ORDER BY rand()
LIMIT $sample_limit
"""

# Count candidates that have at least one HAS_ERROR sibling.
_BREAKDOWN_ERRORS_QUERY = """
MATCH (n:IMASNode)-[:IN_IDS]->(ids:IDS)
WHERE n.node_category IN $sn_categories
  AND n.description IS NOT NULL
  AND n.description <> ''
  AND ids.id <> 'core_instant_changes'
  AND NOT (n.data_type IN ['STRUCTURE', 'STRUCT_ARRAY'])
  AND EXISTS { (n)-[:HAS_ERROR]->(:IMASNode) }
RETURN count(n) AS has_errors_count
"""


def report_extract_breakdown(facility_ids: list[str] | None = None) -> dict:
    """Return a diagnostic breakdown of extractable DD paths by node_type and
    node_category.

    Queries the graph for all nodes matching the extraction filter
    (``node_category IN SN_SOURCE_CATEGORIES`` AND leaf invariant
    ``data_type NOT IN STRUCTURE/STRUCT_ARRAY``) and returns counts grouped by
    ``(node_type, node_category, data_type)`` plus up to 5 random sample paths
    per non-dynamic bucket and the count of candidates with HAS_ERROR siblings.

    Args:
        facility_ids: Reserved for future filtering; not currently used.
            DD nodes are not facility-scoped.

    Returns:
        Dict with keys:

        - **total** (*int*): Total qualifying nodes.
        - **by_node_type** (*dict*): Count per ``node_type`` value (``None`` key
          for nodes where ``node_type`` is not set).
        - **by_category** (*dict*): Count per ``node_category`` value.
        - **by_data_type** (*dict*): Count per ``data_type`` value — proves no
          STRUCTURE/STRUCT_ARRAY containers are admitted.
        - **has_errors_count** (*int*): Number of candidates with at least one
          HAS_ERROR sibling (error-sibling minting input).
        - **samples** (*dict*): Up to 5 random path IDs per
          ``"{node_type}/{node_category}"`` bucket for non-dynamic node_types.
    """
    from iter_codex.graph.client import GraphClient

    params = {"sn_categories": list(SN_SOURCE_CATEGORIES)}

    with GraphClient() as gc:
        count_rows = list(gc.query(_BREAKDOWN_QUERY, **params))
        sample_rows = list(
            gc.query(_BREAKDOWN_SAMPLES_QUERY, sample_limit=50, **params)
        )
        errors_rows = list(gc.query(_BREAKDOWN_ERRORS_QUERY, **params))

    total = 0
    by_node_type: dict = {}
    by_category: dict = {}
    by_data_type: dict = {}

    for row in count_rows:
        nt = row["node_type"]
        nc = row["node_category"]
        dt = row["data_type"]
        cnt = row["cnt"]
        total += cnt
        by_node_type[nt] = by_node_type.get(nt, 0) + cnt
        by_category[nc] = by_category.get(nc, 0) + cnt
        by_data_type[dt] = by_data_type.get(dt, 0) + cnt

    has_errors_count = errors_rows[0]["has_errors_count"] if errors_rows else 0

    # Collect up to 5 sample paths per (node_type, node_category) bucket
    # for newly-admitted (non-dynamic) node_types.
    samples: dict[str, list[str]] = {}
    for row in sample_rows:
        nt = row["node_type"] or "none"
        nc = row["node_category"]
        key = f"{nt}/{nc}"
        bucket = samples.setdefault(key, [])
        if len(bucket) < 5:
            bucket.append(row["path"])

    return {
        "total": total,
        "by_node_type": by_node_type,
        "by_category": by_category,
        "by_data_type": by_data_type,
        "has_errors_count": has_errors_count,
        "samples": samples,
    }


def dd_path_exists(path: str) -> bool:
    """Whether ``path`` exists as an IMASNode in the DD graph.

    Distinguishes a genuinely non-existent path (fixture typo / renamed DD
    path) from one that exists but is merely not admitted as a standard-name
    source. ``IMASNode.id`` is the full DD path.

    Fail-safe: if the graph is unreachable, returns ``True`` (treat existence
    as unknown rather than asserting a path is missing from the DD). This keeps
    the helper usable from diagnostic logging without ever crashing a caller
    or requiring a live graph in mock-tier tests.
    """
    try:
        from iter_codex.graph.client import GraphClient

        with GraphClient() as gc:
            rows = list(
                gc.query(
                    "MATCH (n:IMASNode {id: $path}) RETURN count(n) AS c",
                    path=path,
                )
            )
        return bool(rows) and rows[0].get("c", 0) > 0
    except Exception:
        return True


def extract_dd_candidates(
    *,
    ids_filter: str | None = None,
    domain_filter: str | None = None,
    limit: int | None = 5000,
    existing_names: set[str] | None = None,
    on_status: Callable[[str], None] | None = None,
    from_model: str | None = None,
    force: bool = False,
    name_only: bool = False,
    name_only_batch_size: int = 50,
    max_batch_size: int = 25,
    max_tokens: int | None = None,
    write_skipped: bool = True,
    explicit_paths: list[str] | None = None,
) -> list[ExtractionBatch]:
    """Extract candidate quantities from IMAS DD paths with enriched context.

    Queries IMASNode paths from the graph with full context: authoritative unit,
    cluster siblings, coordinates, parent structure, and LLM-enriched descriptions.
    Classifies paths (quantity vs metadata vs skip), selects primary cluster per
    path, and groups **globally** by (cluster × unit) for unit-safe batching.

    Args:
        ids_filter: Restrict to specific IDS (e.g., "equilibrium")
        domain_filter: Restrict to physics domain
        limit: Max paths to extract (None = unlimited; default 5000)
        existing_names: Known standard names for dedup awareness
        on_status: Optional callback ``(text: str) -> None`` for progress updates
        from_model: Only return paths whose existing StandardName was generated
            by a model containing this substring
        force: When False, exclude paths that already have a non-stale/non-failed
            StandardNameSource node (skip already-processed).
        name_only: When True, use the coarser name-only grouping
            (``physics_domain × unit``) via :func:`group_for_name_only`
            instead of :func:`group_by_concept_and_unit`. Batches are
            tagged ``mode="names"`` so the compose worker picks the
            lean user prompt.
        name_only_batch_size: Maximum items per batch when ``name_only``
            is True.
        max_batch_size: Maximum items per batch in full compose mode.
        max_tokens: When set, apply a pre-flight token check that
            binary-splits any batch exceeding this estimated token count.
        write_skipped: When True (default), write disqualified/skipped
            sources to the graph as StandardNameSource nodes. Set False
            for benchmark runs to avoid graph side effects.
        explicit_paths: When provided, extract only these specific DD paths
            instead of querying the graph with filters. Used by ``sn bench``
            for reproducible benchmarks with a fixed reference dataset.
            Overrides ids_filter, domain_filter, from_model, force, and limit.

    Returns:
        List of ExtractionBatch objects grouped by (primary_cluster, unit)
    """
    from iter_codex.graph.client import GraphClient

    # Emit a diagnostic breakdown of eligible DD paths (grouped by
    # node_type × node_category) before any graph query or LLM spend.
    if logger.isEnabledFor(logging.INFO):
        try:
            _bd = report_extract_breakdown()
            logger.info(
                "DD extract breakdown — total=%d | node_types=%s | categories=%s"
                " | data_types=%s | has_errors=%d",
                _bd["total"],
                {str(k): v for k, v in _bd["by_node_type"].items()},
                _bd["by_category"],
                _bd["by_data_type"],
                _bd["has_errors_count"],
            )
            if _bd["samples"]:
                for bucket, paths in sorted(_bd["samples"].items()):
                    logger.info("  sample[%s]: %s", bucket, paths[:3])
        except Exception as exc:
            logger.debug("report_extract_breakdown skipped: %s", exc)

    def _status(text: str) -> None:
        if on_status:
            on_status(text)

    if existing_names is None:
        existing_names = set()

    _status("querying graph…")

    with GraphClient() as gc:
        # Resolve DD version and COCOS convention (single source of truth)
        dv_row = next(
            iter(
                gc.query("""
                MATCH (dv:DDVersion {is_current: true})
                OPTIONAL MATCH (dv)-[:HAS_COCOS]->(c:COCOS)
                RETURN dv.id AS dd_version, dv.cocos AS cocos_version,
                       properties(c) AS cocos_params
            """)
            ),
            None,
        )
        dd_version = dv_row["dd_version"] if dv_row else None
        cocos_version = dv_row["cocos_version"] if dv_row else None
        cocos_params = dv_row["cocos_params"] if dv_row else None

        if explicit_paths:
            # Fixed-path mode: bypass all dynamic filters, use exact path list.
            # Used by sn bench for reproducible benchmarks.
            where_clause = (
                "n.id IN $explicit_paths "
                "AND coalesce(n.lifecycle_status, '') <> 'removed'"
            )
            params = {"explicit_paths": explicit_paths}
            limit_clause = ""
            query = _ENRICHED_QUERY_TPL.format(
                where_clause=where_clause, limit_clause=limit_clause
            )
            _status(f"fetching {len(explicit_paths)} explicit paths…")
            results = list(gc.query(query, **params))
        else:
            params: dict = {"sn_categories": list(SN_SOURCE_CATEGORIES)}
            if limit is not None:
                params["limit"] = limit
            where_parts = [
                # node_category is the authoritative namability taxonomy; node_type
                # (dynamic/static/constant) is orthogonal and must NOT gate extraction.
                "n.node_category IN $sn_categories",
                "n.description IS NOT NULL",
                "n.description <> ''",
                # Leaf invariant — exclude container nodes (STRUCTURE/STRUCT_ARRAY)
                # that wrap sub-fields and carry no physics value themselves
                # (e.g. summary/global_quantities/q_95{value,source}). EXCEPT the
                # signal signature: a STRUCTURE/STRUCT_ARRAY quantity whose only
                # quantity content is its own array payload — it has a `/data`
                # child and NO quantity child (e.g. magnetics/ip, nbi/unit/
                # power_launched). These ARE the nameable signal; admit them.
                "("
                "NOT (n.data_type IN ['STRUCTURE', 'STRUCT_ARRAY']) "
                "OR ("
                "  n.node_category = 'quantity' "
                "  AND EXISTS { MATCH (d:IMASNode)-[:HAS_PARENT]->(n) "
                "               WHERE d.id = n.id + '/data' } "
                "  AND NOT EXISTS { MATCH (q:IMASNode)-[:HAS_PARENT]->(n) "
                "                   WHERE q.node_category = 'quantity' } "
                ")"
                ")",
                # Whole-IDS dedup policy, mirrored at query level:
                # core_instant_changes duplicates core_profiles with a
                # "change in X" prefix.
                # Push into Cypher so LIMIT/ORDER BY pagination doesn't fill a batch
                # entirely with paths the classifier will reject.
                "ids.id <> 'core_instant_changes'",
                # DD-version gate: nodes absent from the current DD (removed or
                # renamed away in a newer major version) must never seed a
                # source — standard names are grounded in current-DD semantics.
                "coalesce(n.lifecycle_status, '') <> 'removed'",
            ]
            if ids_filter:
                where_parts.append("ids.id = $ids_filter")
                params["ids_filter"] = ids_filter
            if domain_filter:
                where_parts.append("n.physics_domain = $domain_filter")
                params["domain_filter"] = domain_filter
            if from_model:
                where_parts.append(
                    "EXISTS { MATCH (n)-[:HAS_STANDARD_NAME]->(sn:StandardName) "
                    "WHERE sn.model CONTAINS $from_model }"
                )
                params["from_model"] = from_model
            if not force:
                where_parts.append(
                    "NOT EXISTS { MATCH (sns:StandardNameSource {source_id: n.id, source_type: 'dd'}) "
                    "WHERE NOT (sns.status IN ['stale', 'failed', 'extracted']) }"
                )

            where_clause = " AND ".join(where_parts)
            limit_clause = "LIMIT $limit" if limit is not None else ""
            query = _ENRICHED_QUERY_TPL.format(
                where_clause=where_clause, limit_clause=limit_clause
            )

            _status(
                f"running enriched query (limit={'∞' if limit is None else limit})…"
            )
            results = list(gc.query(query, **params))

        if not results:
            logger.info("No DD paths found matching filters")
            return []

        # Materialise has_errors / error_node_ids from the pattern comprehension.
        # error_node_ids is a Cypher list (may be empty list, not None).
        for row in results:
            error_ids = row.get("error_node_ids") or []
            row["error_node_ids"] = list(error_ids)
            row["has_errors"] = bool(error_ids)

        _status(f"found {len(results)} paths, resolving units…")

        _resolve_authoritative_unit_edges(results)

        if write_skipped:
            _persist_unit_declaration_conflicts(results, dd_version)

        # Resolve authoritative unit: prefer HAS_UNIT relationship, fall back to node property
        for row in results:
            row["unit"] = (
                None
                if len(row.get("unit_relationships") or []) > 1
                else row.get("unit_from_rel") or row.get("unit") or None
            )

        results = _apply_typed_dd_resolutions(results, dd_version)

        # Apply DD unit override/skip config — fixes upstream defects and
        # records unresolvable paths as skipped StandardNameSource records.
        # This is data normalization: it both fixes units AND skips unparseable ones.
        results = _apply_unit_overrides(
            results, source_type="dd", write_skipped=write_skipped
        )
        if not results:
            logger.info("No DD paths remain after unit override filtering")
            return []

        # Unified source qualification: replaces the former stacked chain of
        # mixed-unit filter, skip-by-design, and extract-deny. Each path is
        # converted to a SourceCandidate and evaluated by qualify_dd().
        results = _qualify_sources(
            results, source_type="dd", write_skipped=write_skipped
        )
        if not results:
            logger.info("No DD paths remain after source qualification")
            return []

        # Collect cluster IDs for sibling lookup
        cluster_ids = {r["cluster_id"] for r in results if r.get("cluster_id")}
        siblings_by_cluster: dict[str, list[dict]] = {}
        if cluster_ids:
            _status(f"fetching siblings for {len(cluster_ids)} clusters…")
            path_set = {r["path"] for r in results}
            sib_results = list(
                gc.query(
                    _SIBLINGS_QUERY,
                    cluster_ids=sorted(cluster_ids),
                    exclude_paths=sorted(path_set),
                )
            )
            for sr in sib_results:
                cid = sr["cluster_id"]
                siblings_by_cluster.setdefault(cid, []).append(
                    {
                        "path": sr["sibling_path"],
                        "unit": sr.get("sibling_unit"),
                        "description": sr.get("sibling_desc", ""),
                    }
                )

    # Attach siblings to each result
    for row in results:
        cid = row.get("cluster_id")
        if cid and cid in siblings_by_cluster:
            row["cluster_siblings"] = siblings_by_cluster[cid][:10]
        else:
            row["cluster_siblings"] = []

    # --- Enrichment layer: classify, deduplicate, select primary cluster ----
    _status(f"classifying {len(results)} paths…")
    from iter_codex.standard_names.enrichment import (
        enrich_paths,
        group_by_concept_and_unit,
        group_for_name_only,
    )

    enriched = enrich_paths(results)

    if not enriched:
        logger.info("No quantity paths after classification")
        return []

    # Group GLOBALLY by (primary_cluster × unit) — same concept across IDSs
    # gets batched together for coherent naming.  In ``name_only`` mode
    # use the coarser (physics_domain × unit) grouping for higher
    # throughput during bootstrap (the name-only grouping strategy).
    if name_only:
        _status(
            f"grouping {len(enriched)} quantities by "
            f"(physics_domain × unit) [name_only]…"
        )
        batches = group_for_name_only(
            enriched,
            batch_size=name_only_batch_size,
            existing_names=existing_names,
            max_tokens=max_tokens,
        )
    else:
        _status(f"grouping {len(enriched)} quantities into batches…")
        batches = group_by_concept_and_unit(
            enriched,
            max_batch_size=max_batch_size,
            existing_names=existing_names,
            max_tokens=max_tokens,
        )

    logger.info(
        "Extracted %d batches from %d DD paths (%d clusters, force=%s)",
        len(batches),
        len(results),
        len(cluster_ids),
        force,
    )

    # Propagate COCOS metadata to batches
    for batch in batches:
        batch.dd_version = dd_version
        batch.cocos_version = cocos_version
        batch.cocos_params = cocos_params

    return batches


# Targeted extraction query — single path with full context
_TARGETED_PATH_QUERY = """
MATCH (n:IMASNode {id: $path})-[:IN_IDS]->(ids:IDS)
OPTIONAL MATCH (n)-[:HAS_UNIT]->(u:Unit)
WITH n, ids, u ORDER BY u.id
WITH n, ids, collect(DISTINCT u.id) AS unit_rels
OPTIONAL MATCH (n)-[:IN_CLUSTER]->(c:IMASSemanticCluster)
OPTIONAL MATCH (n)-[:HAS_PARENT]->(parent:IMASNode)
OPTIONAL MATCH (n)-[:HAS_COORDINATE]->(coord:IMASNode)
OPTIONAL MATCH (coord)-[:HAS_UNIT]->(cu:Unit)
RETURN n.id AS path,
       n.description AS description,
       n.documentation AS documentation,
       n.unit AS unit,
       CASE WHEN size(unit_rels) = 1 THEN head(unit_rels) ELSE null END AS unit_from_rel,
       unit_rels AS unit_relationships,
       n.data_type AS data_type,
       n.physics_domain AS physics_domain,
       n.keywords AS keywords,
       n.node_category AS node_category,
       n.ndim AS ndim,
       n.lifecycle_status AS lifecycle_status,
       n.cocos_transformation_type AS cocos_label,
       n.cocos_transformation_expression AS cocos_expression,
       ids.id AS ids_name,
       c.label AS cluster_label,
       c.id AS cluster_id,
       c.description AS cluster_description,
       parent.id AS parent_path,
       parent.description AS parent_description,
       parent.data_type AS parent_type,
       coord.id AS coord_path,
       coord.description AS coord_description,
       cu.id AS coord_unit
"""


def extract_specific_paths(
    paths: list[str],
    *,
    existing_names: set[str] | None = None,
    on_status: Callable[[str], None] | None = None,
    write_side_effects: bool = True,
) -> list[ExtractionBatch]:
    """Extract specific DD paths with full context — bypasses classifier.

    Used for targeted debugging via ``--paths`` CLI flag. Each path becomes
    its own batch (serial processing) with rich context including the
    previous StandardName metadata and all DD paths linked to that name.

    Args:
        paths: Explicit list of DD path IDs to process
        existing_names: Known standard names for dedup awareness in compose
        on_status: Optional progress callback

    Returns:
        List of ExtractionBatch objects — one per path for maximum context
    """
    from iter_codex.graph.client import GraphClient
    from iter_codex.standard_names.enrichment import (
        build_batch_context,
        select_primary_cluster,
    )

    if existing_names is None:
        existing_names = set()

    def _status(text: str) -> None:
        if on_status:
            on_status(text)

    _status(f"fetching {len(paths)} targeted paths…")

    results: list[dict] = []
    with GraphClient() as gc:
        # Resolve extraction DD version and COCOS convention
        dv_row = next(
            iter(
                gc.query("""
                MATCH (dv:DDVersion {is_current: true})
                OPTIONAL MATCH (dv)-[:HAS_COCOS]->(c:COCOS)
                RETURN dv.id AS dd_version, dv.cocos AS cocos_version,
                       properties(c) AS cocos_params
            """)
            ),
            None,
        )
        dd_version = dv_row["dd_version"] if dv_row else None
        cocos_version = dv_row["cocos_version"] if dv_row else None
        cocos_params = dv_row["cocos_params"] if dv_row else None

        for path in paths:
            rows = list(gc.query(_TARGETED_PATH_QUERY, path=path))
            if rows:
                results.extend(rows)
            else:
                logger.warning("Path not found in graph: %s", path)

    if not results:
        logger.info("No targeted paths found in graph")
        return []

    _resolve_authoritative_unit_edges(results)

    if write_side_effects:
        _persist_unit_declaration_conflicts(results, dd_version)

    # Pre-resolve authoritative unit (prefer HAS_UNIT relationship), then
    # apply DD unit override/skip config before further processing.
    for row in results:
        row["unit"] = (
            None
            if len(row.get("unit_relationships") or []) > 1
            else row.get("unit_from_rel") or row.get("unit") or None
        )

    results = _apply_typed_dd_resolutions(results, dd_version)

    results = _apply_unit_overrides(
        results, source_type="dd", write_skipped=write_side_effects
    )

    results = _qualify_sources(
        results, source_type="dd", write_skipped=write_side_effects
    )
    if not results:
        logger.info("No targeted DD paths remain after source qualification")
        return []

    # Deduplicate rows (multi-cluster → multiple rows per path)
    path_base: dict[str, dict] = {}
    path_clusters: dict[str, list[dict]] = {}

    for row in results:
        p = row.get("path", "")
        # Unit already resolved + override-applied above.
        row["cluster_siblings"] = []

        if p not in path_base:
            path_base[p] = dict(row)
            path_clusters[p] = []

        cid = row.get("cluster_id")
        if cid:
            existing_cids = {c["cluster_id"] for c in path_clusters[p]}
            if cid not in existing_cids:
                path_clusters[p].append(
                    {
                        "cluster_id": cid,
                        "cluster_label": row.get("cluster_label") or "",
                        "cluster_description": row.get("cluster_description") or "",
                    }
                )

    # Select primary cluster + attach enrichment
    enriched: list[dict] = []
    for path, base_row in path_base.items():
        clusters = path_clusters.get(path, [])
        primary = select_primary_cluster(clusters)
        base_row["primary_cluster_id"] = primary["cluster_id"] if primary else None
        base_row["primary_cluster_label"] = (
            primary["cluster_label"] if primary else None
        )
        base_row["primary_cluster_description"] = (
            primary["cluster_description"] if primary else None
        )
        base_row["all_clusters"] = clusters
        enriched.append(base_row)

    _status(f"creating {len(enriched)} single-path batches…")

    # One batch per path for maximum context depth
    batches: list[ExtractionBatch] = []
    for item in enriched:
        ids_name = item.get("ids_name", "unknown")
        context = build_batch_context([item], ids_name)
        batches.append(
            ExtractionBatch(
                source="dd",
                group_key=ids_name,
                items=[item],
                context=context,
                existing_names=existing_names,
            )
        )

    logger.info(
        "Extracted %d single-path batches from %d targeted paths",
        len(batches),
        len(enriched),
    )

    # Propagate COCOS metadata to batches
    for batch in batches:
        batch.dd_version = dd_version
        batch.cocos_version = cocos_version
        batch.cocos_params = cocos_params

    return batches
