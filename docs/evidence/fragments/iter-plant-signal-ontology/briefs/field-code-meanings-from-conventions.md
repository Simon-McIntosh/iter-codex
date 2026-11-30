# Coordinator instructions for filling field-code meanings from the naming conventions

Plan section 5 of `iter-plant-signal-ontology` is the authority for what is
delivered. These instructions add the inputs, the reuse map and the rules.

## Inputs

- The documents: `~/.cache/imas-codex-codac-uda/document-census/naming-conventions.tsv`
  lists the naming-convention documents found by records search, with identity,
  file type, current version, scope and a priority. Start with priority 1 (the
  signal and variable naming convention and its naming utility workbook), then
  priority 2. Read each document's own scope: a domain convention defines codes
  for its domain only.
- The fetch route: the project's read-only client, `iter_codex/discovery/icp`
  (`ICPDocuments.fetch(uid, version, storage_dir, expected_type=...)`). Since
  2026-11-23 it fetches any IDM document by identity, GET only and paced. Store
  bytes under `~/.cache/imas-codex-codac-uda/field-code-meanings/documents/`.
  Copy `iter_codex/config/facilities/iter_private.yaml` from the main checkout
  if it is missing in your worktree; never edit the main checkout's copy.
- Text extraction: the project's existing document extraction (the shared
  spreadsheet and document extractors used by plant context); do not write a new
  parser if one exists for the format. Legacy `.doc`/`.xls` formats may need a
  converter; say in the evidence what you used.
- The graph: `ArchiveFieldCode` nodes (259) written by the ontology migration
  (`iter_codex/graph/plant_ontology_migration.py`); the field-code table code in
  `iter_codex/discovery/signals/field_codes.py`, `field_codes_graph.py` and
  `iter_codex/remote/field_code_table.py`.

## The schema change this needs

The migrated `ArchiveFieldCode` holds one `meaning` and one `meaning_source`, with
no domain and no instance context. Section 5 requires an ITER-only, additive
change: a code holds more than one definition (meaning, domain or plant-wide,
source document identity, version and section), and instance context (a reading
from one signal's own source, such as the 28 pilot readings) is held apart from
definitions. Choose the form consistent with the shared schema (a definition
node linked to the code, or multivalued slots), say why in the evidence, and
migrate the existing 28 meanings to instance context with a before-image.

## What the lead has said

- Keep every code node; a code no source defines stays, with an unestablished
  state (2026-11-24).
- Use Lucy's record tools to find documents; the coordinator has done that and
  the census above is the result. Workers cannot call Lucy; if a code's
  definition needs a document the census does not hold, list the code and what
  you looked for in the evidence, and the coordinator searches.
- Any IDM document may be fetched, read-only (2026-11-22).

## Rules

- A meaning is the convention's own definition of the code, with the document
  identity, version and section; never inferred from the letters of a code and
  never from one signal's context.
- Hand checks: one written verdict and reason per item, read against the
  document text, private.
- No real document text, identity or meaning taken from a private document in a
  tracked file; tests use invented codes.
- Graph writes and graph-marked tests run as a job: `env -u SLURM_JOB_ID -u
  SLURM_JOBID sbatch --partition=rigel`, logs on GPFS, each pytest log ending with
  pytest's summary and one EXIT line. Take a private before-image of every
  field-code node you change.
- Rebuild generated models in your worktree after the schema change and say in
  the manifest that the main checkout needs the same.
- Record suite arms as single-line JSON objects with whole test ids; the
  `tests` field is one literal command that parses, and every gate log named in
  the manifest.
- Run `ruff check --fix` and `ruff format` on exactly the files you change.
- Commit locally with a conventional subject and a body, and give `commits` as
  a JSON list of full shas. Do not push or merge.
