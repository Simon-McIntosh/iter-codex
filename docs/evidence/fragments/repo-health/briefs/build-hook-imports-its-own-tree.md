# The build hook imports the package from its own tree

## Goal

An editable build of imas-codex succeeds in an isolated build environment
whose working directory is not the project root.

## Why

`hatch_build_hooks.py` imports `iter_codex.resource_path_accessor` during
`initialize`. It succeeds only when the project root is already on
`sys.path`. That holds when `uv sync` runs from the main checkout. It fails
when a tool builds the tree from elsewhere, as reckon's landing measure does
for its base checkout:

    File ".../landing-base-*/tree/hatch_build_hooks.py", line 238, in initialize
        from iter_codex.resource_path_accessor import ResourcePathAccessor
    ModuleNotFoundError: No module named 'iter_codex'

Evidence:
`/home/ITER/mcintos/.config/reckon/crew/runs/r-20261206T082051818482-names-follow-the-rules-s8/completion-1796653521317162935.json`.
The failure blocks every landing whose gate is measured.

## Done when

- An editable build of a `git archive` of the head, run from a working
  directory outside the tree (`uv build --wheel` or the editable equivalent,
  pointed at the tree path), succeeds. The same build at the base revision
  fails with the error above, as the negative control. Both logs are
  committed under this fragment's directory.
- The hook resolves its imports from its own file's location, not from
  the caller's working directory. Generated models and
  `agents/schema-reference.md` are still produced as before.
- `uv sync --extra test` from the main checkout still succeeds.
- `tests/graph` and `tests/standard_names` under `pytest -n 8` on
  `all_debug` add no failure against base. Both arms reach pytest's summary
  line.
- `ruff check` and `ruff format --check` are clean on the changed paths.

## Scope

- Write paths: `hatch_build_hooks.py`, and this fragment's evidence
  directory `docs/evidence/fragments/repo-health/build-hook/`.
- No dependency or version change.
