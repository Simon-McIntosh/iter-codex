"""Prevent default values from hiding reads of undeclared model attributes."""

from __future__ import annotations

import ast
import os
from dataclasses import dataclass
from pathlib import Path

import pytest

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]

# Package the empty-container aperture is derived from: every module it holds
# that reads an attribute through a literal-name getattr with an empty-container
# default is scanned, whether or not one of the roots below names it.
SOURCE_PACKAGE = Path("iter_codex")

# The aperture is the whole standard-name package, derived from the tree rather
# than listed: a module added anywhere under it is scanned without anyone
# remembering to extend a tuple here.
APERTURE_ROOT = SOURCE_PACKAGE / "standard_names"

# Surfaces that must stay scanned in their own right. They are inside the
# aperture already; naming them keeps a floor on each one, so narrowing the
# aperture cannot quietly drop the review path, the exporter or the loop.
REQUIRED_ROOTS = (
    Path("iter_codex/standard_names/review"),
    Path("iter_codex/standard_names/export.py"),
    Path("iter_codex/standard_names/loop.py"),
)

MODULE_ROOTS = (APERTURE_ROOT, *REQUIRED_ROOTS)

# Bare constructor spellings of an empty container default.
_EMPTY_CONTAINER_CALLS = frozenset({"dict", "frozenset", "list", "set", "tuple"})

# Reads of objects this package does not declare: a library object, a parsed
# grammar node, a module or a plain callable. Keyed by the module that reads it
# as well as the attribute, so an exemption recorded for one read cannot cover a
# new read of the same name somewhere else; the scan asserts every entry is
# still used by a real site.
LEGITIMATELY_ABSENT_DEFAULTED_ATTRIBUTES: dict[tuple[str, str], str] = {
    (
        "iter_codex/graph/schema.py",
        "annotations",
    ): "LinkML owns it: a slot definition carries its lifecycle annotations on "
    "the slot object, so the name resolves against linkml-runtime's objects.",
    (
        "iter_codex/standard_names/export.py",
        "__file__",
    ): "Module metadata is assigned by Python's import machinery.",
    (
        "iter_codex/standard_names/export.py",
        "__version__",
    ): "Distribution metadata is supplied by the installed package.",
    (
        "iter_codex/standard_names/audits.py",
        "converter",
    ): "pint's UnitDefinition converter, an object of the units library.",
    (
        "iter_codex/standard_names/audits.py",
        "is_logarithmic",
    ): "pint's converter, which only some unit definitions carry.",
    (
        "iter_codex/standard_names/audits.py",
        "section_plane",
    ): "A grammar node produced by parse_canonical_name, not a model class.",
    (
        "iter_codex/standard_names/audits.py",
        "op",
    ): "A syntax-tree operator node read through its own operator spelling.",
    (
        "iter_codex/standard_names/dd_gaps.py",
        "iso_format",
    ): "A date-like value; the attribute is tested for before it is called.",
    (
        "iter_codex/standard_names/docs_gates.py",
        "note",
    ): "An advisory record returned by a gate, which may be a plain mapping.",
    (
        "iter_codex/standard_names/grammar_adapter.py",
        "canonical_form",
    ): "A grammar node produced by parse_canonical_name, not a model class.",
    (
        "iter_codex/standard_names/graph_store/__init__.py",
        "__module__",
    ): "A module object's own __name__ owner, supplied by Python.",
    (
        "iter_codex/standard_names/graph_store/graph_foundation.py",
        "op",
    ): "A syntax-tree operator node read through its own operator spelling.",
    (
        "iter_codex/standard_names/kind_derivation.py",
        "decomposition",
    ): "A grammar node produced by parse_canonical_name, not a model class.",
    (
        "iter_codex/standard_names/parents.py",
        "op",
    ): "A syntax-tree operator node read through its own operator spelling.",
    (
        "iter_codex/standard_names/segments.py",
        "cache_clear",
    ): "A callable a caller substitutes; only a memoised one carries the hook.",
    (
        "iter_codex/standard_names/worker_tasks/__init__.py",
        "__module__",
    ): "A module object's own __name__ owner, supplied by Python.",
    (
        "iter_codex/standard_names/worker_tasks/worker_common.py",
        "op",
    ): "A syntax-tree operator node read through its own operator spelling.",
}

# A floor makes a scan that sees nothing fail instead of passing silently. Each
# floor is a ratchet set to the count its own root measures, so a root that
# loses reads reddens on its own rather than hiding inside a union total.

# Floors recording each configured root's literal defaulted reads. The candidate
# count is also checked exactly against an independent walk of the same tree, so
# a scan that narrows cannot be hidden by a floor that still admits the count.
ROOT_CANDIDATE_FLOORS: dict[str, int] = {
    APERTURE_ROOT.as_posix(): 242,
    "iter_codex/standard_names/review": 24,
    "iter_codex/standard_names/export.py": 3,
    "iter_codex/standard_names/loop.py": 9,
}


@dataclass(frozen=True)
class DefaultedAttributeScan:
    """The aperture and violations reported by one static scan."""

    module_count: int
    candidate_count: int
    roots: list[ModuleRootScan]
    empty_container_module_count: int
    empty_container_candidate_count: int
    violations: list[tuple[Path, int, str]]


@dataclass(frozen=True)
class ModuleRootScan:
    """The source and candidate coverage contributed by one configured root."""

    root: Path
    module_count: int
    candidate_count: int


def _python_modules(source_root: Path, module_root: Path) -> list[Path]:
    """Return Python modules contributed by one explicit root.

    A root that is neither a directory nor a file is a configuration fault, so
    it raises naming the path rather than contributing nothing: an unreachable
    root must fail the scan instead of quietly shrinking its aperture.
    """
    candidate = source_root / module_root
    if candidate.is_dir():
        return sorted(candidate.rglob("*.py"))
    if candidate.is_file():
        return [candidate]
    raise FileNotFoundError(
        f"configured module root is neither a directory nor a file: {candidate}"
    )


def _decorator_names(decorators: list[ast.expr]) -> set[str]:
    """Normalize simple and qualified decorator spellings."""
    names: set[str] = set()
    for decorator in decorators:
        if isinstance(decorator, ast.Name):
            names.add(decorator.id)
        elif isinstance(decorator, ast.Attribute):
            names.add(decorator.attr)
        elif isinstance(decorator, ast.Call):
            names.update(_decorator_names([decorator.func]))
    return names


def _empty_container_default(node: ast.expr) -> bool:
    """Whether a default value is an empty container literal or constructor call.

    This is the defect shape: an empty default makes an absent attribute
    indistinguishable from a genuinely empty one at the read site.
    """
    if isinstance(node, ast.List | ast.Tuple | ast.Set):
        return not node.elts
    if isinstance(node, ast.Dict):
        return not node.keys
    if not isinstance(node, ast.Call):
        return False
    if not isinstance(node.func, ast.Name):
        return False
    return (
        node.func.id in _EMPTY_CONTAINER_CALLS and not node.args and not node.keywords
    )


def _parse_module(module: Path) -> ast.Module:
    """Parse one module, naming the file in any syntax error it raises."""
    return ast.parse(module.read_text(), filename=str(module))


def _literal_defaulted_getattrs(tree: ast.Module) -> list[tuple[int, str, ast.expr]]:
    """Return (line, attribute name, default) for one tree's defaulted reads.

    Only a literal attribute name makes a static claim about an attribute a
    class could declare; a computed name cannot be resolved by this scan.
    """
    found: list[tuple[int, str, ast.expr]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if not isinstance(node.func, ast.Name):
            continue
        if node.func.id != "getattr" or len(node.args) != 3:
            continue
        attribute_node = node.args[1]
        if not isinstance(attribute_node, ast.Constant):
            continue
        if not isinstance(attribute_node.value, str):
            continue
        found.append((node.lineno, attribute_node.value, node.args[2]))
    return found


def _independent_defaulted_reads(tree: ast.Module) -> list[tuple[int, str, ast.expr]]:
    """Find literal-name three-argument getattr reads by a second route.

    The scan's counts are compared against this walk so a filter that silently
    narrows cannot pass as a smaller tree. It is deliberately written out again
    rather than sharing the scan's helper: two implementations disagreeing is
    the signal, and one shared helper cannot disagree with itself.
    """
    found: list[tuple[int, str, ast.expr]] = []
    for node in ast.walk(tree):
        if type(node) is not ast.Call:
            continue
        if type(node.func) is not ast.Name or node.func.id != "getattr":
            continue
        if len(node.args) != 3:
            continue
        key = node.args[1]
        if type(key) is ast.Constant and isinstance(key.value, str):
            found.append((node.lineno, key.value, node.args[2]))
    return found


def _declared_class_attributes(tree: ast.Module) -> set[str]:
    """Collect fields and properties declared by the classes in one tree."""
    attributes: set[str] = set()
    for class_node in (
        node for node in ast.walk(tree) if isinstance(node, ast.ClassDef)
    ):
        for member in class_node.body:
            if isinstance(member, ast.AnnAssign) or isinstance(member, ast.Assign):
                targets = (
                    member.targets
                    if isinstance(member, ast.Assign)
                    else [member.target]
                )
                if any(
                    isinstance(target, ast.Name) and target.id == "__slots__"
                    for target in targets
                ):
                    attributes.update(_slots_entries(member))
                    continue
                attributes.update(
                    target.id for target in targets if isinstance(target, ast.Name)
                )
            elif isinstance(member, ast.FunctionDef | ast.AsyncFunctionDef):
                if "property" in _decorator_names(member.decorator_list):
                    attributes.add(member.name)

        for member in ast.walk(class_node):
            if not isinstance(member, ast.Assign | ast.AnnAssign):
                continue
            targets = (
                member.targets if isinstance(member, ast.Assign) else [member.target]
            )
            attributes.update(
                target.attr
                for target in targets
                if isinstance(target, ast.Attribute)
                and isinstance(target.value, ast.Name)
                and target.value.id == "self"
            )
    return attributes


def _slots_entries(member: ast.Assign) -> set[str]:
    """The string entries of a ``__slots__`` assignment."""
    value = member.value
    if not isinstance(value, ast.Tuple | ast.List | ast.Set):
        return set()
    return {
        element.value
        for element in value.elts
        if isinstance(element, ast.Constant) and isinstance(element.value, str)
    }


def _is_recorded_exemption(
    module: Path, source_root: Path, attribute_name: str
) -> bool:
    """Whether this exact module's read of this attribute is recorded."""
    key = (module.relative_to(source_root).as_posix(), attribute_name)
    return key in LEGITIMATELY_ABSENT_DEFAULTED_ATTRIBUTES


def _defaulted_attribute_scan(
    source_root: Path, module_roots: tuple[Path, ...] = MODULE_ROOTS
) -> DefaultedAttributeScan:
    """Scan the configured roots and the tree-derived defect surface.

    Two apertures share one verdict. The declared roots hold every literal-name
    defaulted read of the standard-name surfaces; the aperture root is the whole
    package, so a module added to it is scanned without editing this file. Its
    sibling is derived from the source tree: every module carrying a read whose
    default is an empty container, which is the shape that hides an absent
    attribute. Both facts come from one parse of each module, because parsing
    the trees dominates the scan.
    """
    declared_attributes: set[str] = set()
    package_reads: dict[Path, list[tuple[int, str, ast.expr]]] = {}
    for module in sorted((source_root / SOURCE_PACKAGE).rglob("*.py")):
        tree = _parse_module(module)
        declared_attributes.update(_declared_class_attributes(tree))
        package_reads[module] = _literal_defaulted_getattrs(tree)

    candidates: dict[tuple[Path, int], str] = {}
    violations: dict[tuple[Path, int], str] = {}
    roots: list[ModuleRootScan] = []
    for module_root in module_roots:
        modules = _python_modules(source_root, module_root)
        root_candidate_count = 0
        for module in modules:
            reads = package_reads.get(module)
            if reads is None:
                reads = _literal_defaulted_getattrs(_parse_module(module))
            for line, attribute_name, _default in reads:
                root_candidate_count += 1
                candidates[(module, line)] = attribute_name
                if attribute_name in declared_attributes:
                    continue
                if _is_recorded_exemption(module, source_root, attribute_name):
                    continue
                violations[(module, line)] = attribute_name
        roots.append(
            ModuleRootScan(
                root=module_root,
                module_count=len(modules),
                candidate_count=root_candidate_count,
            )
        )
    empty_container_modules = 0
    empty_container_candidates = 0
    for module in sorted(package_reads):
        empty_reads = [
            (line, attribute_name)
            for line, attribute_name, default in package_reads[module]
            if _empty_container_default(default)
        ]
        if not empty_reads:
            continue
        empty_container_modules += 1
        for line, attribute_name in empty_reads:
            empty_container_candidates += 1
            candidates[(module, line)] = attribute_name
            if attribute_name in declared_attributes:
                continue
            if _is_recorded_exemption(module, source_root, attribute_name):
                continue
            violations[(module, line)] = attribute_name

    return DefaultedAttributeScan(
        module_count=sum(root.module_count for root in roots),
        candidate_count=len(candidates),
        roots=roots,
        empty_container_module_count=empty_container_modules,
        empty_container_candidate_count=empty_container_candidates,
        violations=[
            (module, line, attribute_name)
            for (module, line), attribute_name in sorted(
                violations.items(), key=lambda entry: (str(entry[0][0]), entry[0][1])
            )
        ],
    )


def _undeclared_defaulted_attributes(source_root: Path) -> list[tuple[Path, int, str]]:
    """Return violations for callers that only need the guard verdict."""
    return _defaulted_attribute_scan(source_root).violations


def test_every_configured_root_is_scanned_over_its_whole_tree() -> None:
    """Each root's coverage matches an independent walk of the same modules.

    A root counts as covered when the scan sees exactly the reads a second,
    simpler walk finds in the modules on disk, so a filter that narrows cannot
    pass as a smaller tree, and each root carries its own floor rather than
    leaning on the union.
    """
    scan = _defaulted_attribute_scan(REPOSITORY_ROOT)
    measured = {root.root.as_posix(): root for root in scan.roots}

    for root_name, floor in ROOT_CANDIDATE_FLOORS.items():
        root = Path(root_name)
        assert root_name in measured, f"configured root was not scanned: {root}"
        module_scan = measured[root_name]
        modules = _python_modules(REPOSITORY_ROOT, root)
        assert module_scan.module_count == len(modules), (
            f"{root_name}: the scan covered {module_scan.module_count} modules, "
            f"the tree holds {len(modules)}"
        )
        independent = sum(
            len(_independent_defaulted_reads(_parse_module(module)))
            for module in modules
        )
        assert module_scan.candidate_count == independent, (
            f"{root_name}: the scan found {module_scan.candidate_count} literal "
            f"defaulted reads, an independent walk found {independent}"
        )
        assert module_scan.candidate_count >= floor, (
            f"{root_name}: {module_scan.candidate_count} literal defaulted getattr "
            f"calls, below this root's ratchet floor of {floor}: the floor records "
            "the aperture this root measures, so raise it when the tree grows and "
            "never lower it to make a failure go away"
        )


def test_empty_container_defaulted_surface_is_covered() -> None:
    """The defect shape's aperture is derived from the tree, not from a root list."""
    scan = _defaulted_attribute_scan(REPOSITORY_ROOT)

    modules = 0
    candidates = 0
    for module in sorted((REPOSITORY_ROOT / SOURCE_PACKAGE).rglob("*.py")):
        empty_reads = [
            read
            for read in _independent_defaulted_reads(_parse_module(module))
            if _empty_container_default(read[2])
        ]
        if empty_reads:
            modules += 1
            candidates += len(empty_reads)

    assert scan.empty_container_module_count == modules, (
        "the empty-container aperture covered "
        f"{scan.empty_container_module_count} modules, an independent walk found "
        f"{modules}: the two must agree because the aperture is the tree"
    )
    assert scan.empty_container_candidate_count == candidates, (
        "the empty-container aperture saw "
        f"{scan.empty_container_candidate_count} reads, an independent walk found "
        f"{candidates}"
    )
    assert candidates > 0, (
        "no module in the package carries an empty-container defaulted read, so "
        "the aperture measured nothing: check the scan before trusting its verdict."
    )


def test_defaulted_literal_attributes_are_declared() -> None:
    """A default may not turn an undeclared attribute read into empty evidence."""
    scan = _defaulted_attribute_scan(REPOSITORY_ROOT)

    violations = scan.violations
    rendered = "\n".join(
        f"{path.relative_to(REPOSITORY_ROOT)}:{line}: {attribute_name}"
        for path, line, attribute_name in violations
    )
    assert not violations, f"defaulted undeclared attributes:\n{rendered}"


def test_every_recorded_exemption_names_a_live_read_site() -> None:
    """An exemption that no read uses is a stale licence to read anything again.

    Each entry names the module that reads the attribute, so removing the read
    must remove the exemption with it. This test is what keeps the list from
    becoming a blanket permission: an unused entry reddens exactly like an
    undeclared read.
    """
    scanned: set[tuple[str, str]] = set()
    for module in sorted((REPOSITORY_ROOT / SOURCE_PACKAGE).rglob("*.py")):
        relative = module.relative_to(REPOSITORY_ROOT).as_posix()
        for _line, attribute_name, _default in _independent_defaulted_reads(
            _parse_module(module)
        ):
            scanned.add((relative, attribute_name))

    unused = sorted(
        key for key in LEGITIMATELY_ABSENT_DEFAULTED_ATTRIBUTES if key not in scanned
    )
    assert not unused, "exemptions that no module reads any more: " + ", ".join(
        f"{module}: {attribute}" for module, attribute in unused
    )


def test_defaulted_literal_attribute_fixture_is_reported(tmp_path: Path) -> None:
    """The guard has a permanent counterexample independent of production code."""
    source_file = tmp_path / "iter_codex/standard_names/review/fixture.py"
    source_file.parent.mkdir(parents=True)
    source_file.write_text('getattr(subject, "fixture_missing", [])\n')

    scan = _defaulted_attribute_scan(tmp_path, (source_file.relative_to(tmp_path),))

    assert scan.candidate_count == 1
    assert scan.violations == [(source_file, 1, "fixture_missing")]


@pytest.mark.parametrize("case", ["absent", "special-file"])
def test_misspelled_module_root_raises(tmp_path: Path, case: str) -> None:
    """A configured root that resolves to nothing must fail, not shrink silently.

    The refusal names a path that is neither a directory nor a regular file, so
    both halves of that condition are driven, not just the absent half.
    """
    if case == "absent":
        configured_root = Path("iter_codex/standard_names/reviwe")
    else:
        configured_root = Path("iter_codex/standard_names/review/guard-probe")
        (tmp_path / configured_root).parent.mkdir(parents=True, exist_ok=True)
        os.mkfifo(tmp_path / configured_root)

    with pytest.raises(FileNotFoundError) as refusal:
        _defaulted_attribute_scan(tmp_path, (configured_root,))

    assert str(tmp_path / configured_root) in str(refusal.value)
