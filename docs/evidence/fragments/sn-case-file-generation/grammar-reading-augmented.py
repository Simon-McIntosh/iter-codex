"""Show a name blocked on an added term becomes generable with that term.

The additions proposed in ``grammar-reading-additions.json`` were not in the
grammar the proposal was made on, so the names they unblock were refused then.
This driver has two modes.

With ``--released DIR`` it runs the same strict-parse and compose calls against
a released grammar tree and reports each spelling's refusal before the release
from the recorded pre-addition run, so one command shows before and after.

Without it, it proves the additions are sufficient and sufficient *alone*: it
copies the installed grammar package into scratch, inserts each proposed token
into the copy's vocabulary, and then, against that copy only,

* strict-parses every spelling the addition claims to unblock,
* generates each such name from a structured request through the grammar
  library's own composer,
* round-trips the generated name back through the parser,

while the same calls against the unmodified installed grammar are refused. The
shared grammar repository is never written: the copy lives under ``$TMPDIR`` and
is removed before the driver exits.

Usage::

    uv run python docs/evidence/fragments/sn-case-file-generation/grammar-reading-augmented.py \\
        --json grammar-reading-augmented.json
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ADDITIONS = ROOT / "grammar-reading-additions.json"
OUTPUT = ROOT / "grammar-reading-augmented.json"
RELEASED = ROOT / "grammar-reading-released.json"
BEFORE = ROOT / "grammar-reading-augmented.json"

# Each addition inserts one entry into one vocabulary file. The anchor is the
# mapping key the entry belongs under, at a two-space indent.
INSERTS: dict[str, dict[str, str]] = {
    "locus_registry.yml": {
        "loci": (
            "  effective_plasma_boundary:\n"
            "    type: position\n"
            "    allowed_relations: [at, of]\n"
            "    definition: >-\n"
            "      The plasma boundary a source selects for a quantity when it is\n"
            "      not the last closed flux surface: the flux surface the source\n"
            "      names as its plasma boundary.\n"
            "  safety_factor_minimum_position:\n"
            "    type: position\n"
            "    allowed_relations: [at, of]\n"
            "    definition: >-\n"
            "      The magnetic flux surface on which the signed safety factor\n"
            "      reaches its minimum.\n"
        )
    },
    "physical_bases.yml": {
        "bases": (
            "  flux_expansion_factor:\n"
            "    aliases: []\n"
            "    kind: scalar\n"
            "    definition: >-\n"
            "      The ratio of poloidal magnetic-field strength at one stated\n"
            "      location to that at another, expressing the local expansion of\n"
            "      the flux bundle between them.\n"
        )
    },
}

PROBE = r"""
import json, sys
from imas_standard_names import (
    parse, compose, StandardNameIR, get_grammar_context,
)
from imas_standard_names.grammar.ir import QuantityOrCarrier, LocusRef, BaseKind
from imas_standard_names.grammar.ir import LocusRelation, LocusType

REQUESTS = json.loads(sys.argv[1])
out = {"grammar": __import__("imas_standard_names").__file__, "names": []}
for req in REQUESTS:
    row = {"name": req["target"], "addition": req["addition"]}
    try:
        parse(req["target"], strict=True)
        row["parsed_strict"] = True
        row["parse_error"] = ""
    except Exception as error:
        row["parsed_strict"] = False
        row["parse_error"] = str(error)[:200]
    try:
        ir = StandardNameIR(
            base=QuantityOrCarrier(token=req["base"], kind=BaseKind.QUANTITY),
            locus=LocusRef(
                relation=LocusRelation.AT if req["relation"] == "at" else LocusRelation.OF,
                token=req["locus"],
                qualifiers=tuple(req["qualifiers"]),
                type=LocusType(req["locus_type"]),
            ),
        )
        generated = compose(ir)
        row["generated"] = generated
        row["generated_parses_strict"] = False
        try:
            parse(generated, strict=True)
            row["generated_parses_strict"] = True
        except Exception as error:
            row["generated_error"] = str(error)[:200]
    except Exception as error:
        row["generated"] = ""
        row["generated_parses_strict"] = False
        row["generated_error"] = f"{type(error).__name__}: {error}"[:200]
    out["names"].append(row)
print(json.dumps(out))
"""


def package_dir() -> Path:
    import imas_standard_names

    return Path(imas_standard_names.__file__).resolve().parent


def build_copy() -> tuple[Path, Path]:
    """Copy the installed package into scratch and insert the additions."""
    scratch = Path(
        tempfile.mkdtemp(
            prefix="grammar-augmented-", dir=os.environ.get("TMPDIR", "/tmp")
        )
    )
    target = scratch / "imas_standard_names"
    shutil.copytree(package_dir(), target, symlinks=False)
    vocab = target / "grammar" / "vocabularies"
    for filename, inserts in INSERTS.items():
        path = vocab / filename
        text = path.read_text(encoding="utf-8")
        for anchor, block in inserts.items():
            marker = f"{anchor}:\n"
            if marker not in text:
                raise RuntimeError(f"{path} has no {marker!r} anchor")
            text = text.replace(marker, marker + block, 1)
        path.write_text(text, encoding="utf-8")
    return scratch, target


def regenerate(scratch: Path) -> str:
    """Regenerate the copy's model enums from its vocabulary files.

    The parser's accepted loci and bases are generated StrEnums in
    ``grammar/model_types.py`` and ``grammar/constants.py``, not the YAML read
    at run time, so inserting a token in the YAML is not enough: the copy's
    enums have to be rebuilt, exactly as a grammar release rebuilds them.
    """
    env = dict(os.environ)
    env["PYTHONPATH"] = str(scratch)
    env["RUFF_CACHE_DIR"] = str(scratch / ".ruff-cache")
    result = subprocess.run(
        [sys.executable, "-m", "imas_standard_names.grammar_codegen.generate"],
        env=env,
        cwd=scratch,
        capture_output=True,
        text=True,
        check=False,
    )
    transcript = (result.stdout + result.stderr).strip()
    if result.returncode != 0:
        raise RuntimeError(f"regeneration failed: {transcript[-2000:]}")
    return transcript[-800:]


def run_probe(pythonpath: str, requests: list[dict]) -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = pythonpath
    env.pop("UV_PROJECT_ENVIRONMENT", None)
    result = subprocess.run(
        [sys.executable, "-c", PROBE, json.dumps(requests)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"probe failed: {result.stderr[-2000:]}")
    return json.loads(result.stdout)


def refused_before() -> dict[str, bool]:
    """The refusals the pre-addition run recorded, by target spelling."""
    if not BEFORE.exists():
        return {}
    document = json.loads(BEFORE.read_text())
    return {
        str(row["target"]): bool(row["installed_refuses"])
        for row in document.get("names") or []
    }


def requests_from(additions: dict) -> list[dict]:
    """One structured generation request per unblocked spelling.

    The request is what a name generator hands the grammar library once it has
    chosen the quantity and the locus: a base token, a locus token, the relation
    that joins them, and any locus qualifier. Nothing here knows how to spell a
    name; the library's composer does the spelling.
    """
    specs = {
        "pressure_at_effective_plasma_boundary": (
            "effective_plasma_boundary",
            "pressure",
            "effective_plasma_boundary",
            "at",
            [],
            "position",
        ),
        "density_at_effective_plasma_boundary": (
            "effective_plasma_boundary",
            "density",
            "effective_plasma_boundary",
            "at",
            [],
            "position",
        ),
        "safety_factor_at_safety_factor_minimum_position": (
            "safety_factor_minimum_position",
            "safety_factor",
            "safety_factor_minimum_position",
            "at",
            [],
            "position",
        ),
        "normalized_poloidal_flux_coordinate_at_safety_factor_minimum_position": (
            "safety_factor_minimum_position",
            "normalized_poloidal_flux_coordinate",
            "safety_factor_minimum_position",
            "at",
            [],
            "position",
        ),
        "flux_expansion_factor_at_limiter": (
            "flux_expansion_factor",
            "flux_expansion_factor",
            "limiter",
            "at",
            [],
            "position",
        ),
        "flux_expansion_factor_of_divertor_target": (
            "flux_expansion_factor",
            "flux_expansion_factor",
            "divertor_target",
            "of",
            [],
            "position",
        ),
    }
    requests: list[dict] = []
    for term in additions["terms"]:
        for spelling in term["unblocks"]:
            addition, base, locus, relation, qualifiers, locus_type = specs[spelling]
            requests.append(
                {
                    "addition": addition,
                    "target": spelling,
                    "base": base,
                    "locus": locus,
                    "relation": relation,
                    "qualifiers": qualifiers,
                    "locus_type": locus_type,
                }
            )
    return requests


def check_released(
    root: Path,
    requests: list[dict],
    additions: dict,
    output: Path | None,
) -> int:
    """Re-run the same six requests against a released grammar tree.

    The augmented run above proves the tokens are sufficient when inserted into
    a copy. This check proves the *released* grammar already carries them: it
    makes the same strict-parse and compose calls against the release and
    compares the answer with the refusals the earlier run recorded against the
    grammar the proposal was made on, so the page shows before and after from
    one command rather than two: no name here is refused by the release that is
    supposed to unblock it.
    """
    document_path = output or RELEASED
    before = refused_before()
    result = run_probe(str(root), requests)
    rows: list[dict] = []
    for row, request in zip(result["names"], requests, strict=True):
        rows.append(
            {
                "addition": request["addition"],
                "target": request["target"],
                "refused_before": before.get(request["target"]),
                "released_parses": row["parsed_strict"],
                "released_error": row["parsed_strict"] and "" or row["parse_error"],
                "generated": row.get("generated", ""),
                "generated_parses": row.get("generated_parses_strict", False),
                "generated_matches_target": row.get("generated", "")
                == request["target"],
                "generated_error": row.get("generated_error", ""),
            }
        )
    ok = all(
        row["refused_before"] is True
        and row["released_parses"]
        and row["generated_parses"]
        and row["generated_matches_target"]
        for row in rows
    )
    ruling = additions.get("ruling") or {}
    document = {
        "schema": "grammar-reading-released/1",
        "node": additions["node"],
        "grammar_version_proposed_against": additions["grammar_version"],
        "released_version": ruling.get("released_version"),
        "release_tag": ruling.get("release_tag"),
        "release_commit": ruling.get("release_commit"),
        "released_grammar": result["grammar"],
        "refused_before_source": BEFORE.name if BEFORE.exists() else "absent",
        "names": rows,
        "ok": ok,
        "verdict": "every blocked spelling parses and generates on the release"
        if ok
        else "findings",
    }
    document_path.write_text(json.dumps(document, indent=1, sort_keys=True) + "\n")
    print(
        json.dumps({"ok": ok, "verdict": document["verdict"]}, indent=1),
        file=sys.stderr,
    )
    for row in rows:
        status = (
            "ok  "
            if (
                row["refused_before"]
                and row["released_parses"]
                and row["generated_parses"]
                and row["generated_matches_target"]
            )
            else "FAIL"
        )
        print(
            f"{status} {row['target']:<62} released_parses={row['released_parses']} "
            f"generated={row['generated']!r}",
            file=sys.stderr,
        )
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, default=None)
    parser.add_argument(
        "--released",
        type=Path,
        default=None,
        help=(
            "a directory holding the released imas_standard_names package. The "
            "check then runs against that release instead of copying and "
            "augmenting the installed grammar"
        ),
    )
    args = parser.parse_args(argv)

    additions = json.loads(ADDITIONS.read_text())
    requests = requests_from(additions)

    if args.released is not None:
        return check_released(args.released, requests, additions, args.json)

    args.json = args.json or OUTPUT
    installed = str(package_dir().parent)

    baseline = run_probe(installed, requests)
    scratch, copy = build_copy()
    try:
        transcript = regenerate(scratch)
        augmented = run_probe(str(scratch), requests)
    finally:
        shutil.rmtree(scratch)

    rows = []
    for before, after, request in zip(
        baseline["names"], augmented["names"], requests, strict=True
    ):
        rows.append(
            {
                "addition": request["addition"],
                "target": request["target"],
                "installed_refuses": not before["parsed_strict"],
                "installed_error": before["parse_error"],
                "augmented_parses": after["parsed_strict"],
                "generated": after.get("generated", ""),
                "generated_parses": after.get("generated_parses_strict", False),
                "generated_matches_target": after.get("generated", "")
                == request["target"],
                "generated_error": after.get("generated_error", ""),
            }
        )
    ok = all(
        row["installed_refuses"]
        and row["augmented_parses"]
        and row["generated_parses"]
        and row["generated_matches_target"]
        for row in rows
    )
    document = {
        "schema": "grammar-reading-augmented/1",
        "node": additions["node"],
        "grammar_version": additions["grammar_version"],
        "installed_grammar": baseline["grammar"],
        "augmented_grammar": "scratch copy with the proposed tokens inserted",
        "inserted": {name: list(blocks) for name, blocks in INSERTS.items()},
        "regeneration": transcript,
        "names": rows,
        "ok": ok,
        "verdict": "each addition unblocks and generates its names"
        if ok
        else "findings",
    }
    args.json.write_text(json.dumps(document, indent=1, sort_keys=True) + "\n")
    print(
        json.dumps({"ok": ok, "verdict": document["verdict"]}, indent=1),
        file=sys.stderr,
    )
    for row in rows:
        print(
            f"{'ok  ' if row['installed_refuses'] and row['generated_parses'] and row['generated_matches_target'] else 'FAIL'} "
            f"{row['target']:<62} generated={row['generated']!r}",
            file=sys.stderr,
        )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
