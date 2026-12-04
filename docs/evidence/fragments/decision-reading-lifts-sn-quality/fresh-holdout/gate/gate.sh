#!/bin/bash
set -u
W=/home/ITER/mcintos/Code/.reckon-worktrees/imas-codex-c994bf55fb01/8e101d1f-e306-47cb-a56a-48cba5e5c742/decision-reading-lifts-sn-quality-s14
L=/home/ITER/mcintos/Code/.reckon-worktrees/imas-codex-c994bf55fb01/8e101d1f-e306-47cb-a56a-48cba5e5c742/decision-reading-lifts-sn-quality-s14/docs/evidence/fragments/decision-reading-lifts-sn-quality/fresh-holdout/gate
BASE=b997eeadff503394c20825adda60c350bc881fa6
VENV=/home/ITER/mcintos/Code/imas-codex/.venv
PY=/home/ITER/mcintos/Code/imas-codex/.venv/bin/python
mkdir -p "$L"
D=$(mktemp -d /tmp/s14gate-XXXXXX)
trap 'rm -rf "$D"' EXIT
export TMPDIR=$D

GENERATED="iter_codex/graph/models.py iter_codex/graph/dd_models.py iter_codex/config/models.py iter_codex/graph/schema_context_data.py agents/schema-reference.md"

prepare() {
  tree=$1
  mkdir -p "$tree"
  ln -sfn /home/ITER/mcintos/Code/imas-codex/.env "$tree/.env"
  for f in $GENERATED; do
    mkdir -p "$tree/$(dirname "$f")"
    cp -n "$W/$f" "$tree/$f"
  done
}

run_arm() {
  tree=$1
  log=$2
  label=$3
  echo "# command: env UV_PROJECT_ENVIRONMENT=$VENV PYTHONPATH=$tree $PY -m pytest tests/standard_names -p no:cacheprovider --timeout=120" > "$log"
  echo "# arm: $label" >> "$log"
  echo "# cwd: $tree" >> "$log"
  cd "$tree" || return 1
  echo "# module: $(PYTHONPATH="$tree" "$PY" -c 'import iter_codex; print(iter_codex.__file__)' 2>&1)" >> "$log"
  UV_PROJECT_ENVIRONMENT="$VENV" PYTHONPATH="$tree" "$PY" -m pytest tests/standard_names \
    -p no:cacheprovider --timeout=120 >> "$log" 2>&1
  echo "EXIT=$?" >> "$log"
  cd / || true
}

git -C "$W" archive "$BASE" | tar -x -C "$D" --one-top-level=base
git -C "$W" archive HEAD | tar -x -C "$D" --one-top-level=head
prepare "$D/base"
prepare "$D/head"
run_arm "$D/base" "$L/before.log" "base $BASE"
run_arm "$D/head" "$L/after.log" "head $(git -C "$W" rev-parse HEAD)"
echo GATE-DONE