#!/bin/bash
# One arm of the CLI-logging suite gate, run at one revision.
#
# Both arms extract their tree with `git archive` at the revision under test,
# so the only factor that differs between them is the code. The fenced worker's
# gate conditions are reconstructed in a private mount namespace: a read-only
# tmpfs /tmp with a writable /tmp/scratch, and the inherited read-only /home,
# with TMPDIR pointing at the writable scratch subtree.
#
# The installed imas-standard-names package in the shared environment cannot
# import this tree (its domain vocabulary moved on), so both arms hold the
# pre-refactor package, extracted from that repository's history.
#
# usage: run_logging_arm.sh <arm> <revision>
set -u

ARM=${1:?arm}
REV=${2:?revision}

RUN=${RECKON_RUN_DIR:?RECKON_RUN_DIR must name the run directory}
WT=${RECKON_WORKTREE:?RECKON_WORKTREE must name the worktree to archive}
VENV=${RECKON_VENV:?RECKON_VENV must name the project virtualenv}
SHADOW=${RECKON_ISN_SHADOW:?RECKON_ISN_SHADOW must name the held ISN package}
SCRATCH=$RUN/arms/scratch/$ARM
LOG=$RUN/arms/logs/$ARM.log

# The scratch tree this arm owns, and nothing else.
ls -ld "$SCRATCH" 2>/dev/null && rm -rf "$SCRATCH"
mkdir -p "$SCRATCH" "$RUN/arms/logs"

SHA=$(git -C "$WT" rev-parse "$REV") || { echo "cannot resolve $REV" >&2; exit 2; }

TREEPATH=$SCRATCH/tree
mkdir -p "$TREEPATH"
( cd "$WT" && git archive "$SHA" ) | tar -x -C "$TREEPATH"
# gitignored generated modules are absent from an archive; take the checkout's.
for f in iter_codex/graph/models.py iter_codex/graph/dd_models.py \
         iter_codex/config/models.py iter_codex/graph/schema_context_data.py \
         agents/schema-reference.md; do
  mkdir -p "$TREEPATH/$(dirname "$f")"
  if [ -e "$WT/$f" ]; then cp -n "$WT/$f" "$TREEPATH/$f"; fi
done

{
  echo "# revision: $SHA tree=archive @ $TREEPATH command=cd $TREEPATH && UV_PROJECT_ENVIRONMENT=$VENV PYTHONPATH=$SHADOW:$TREEPATH uv run --no-sync pytest -p no:cacheprovider tests/standard_names/"
  echo "# arm:            $ARM"
  echo "# fence:          tmp=ro home=ro isn=held-pre-refactor"
  echo "# host:           $(hostname -s) job=${SLURM_JOB_ID:-none}"
} > "$LOG"

cd "$TREEPATH" || exit 2
"$VENV/bin/python" -c 'import os, iter_codex; print("ITER_MODULE=" + iter_codex.__file__); print("CWD=" + os.getcwd())' >> "$LOG" 2>&1 || true
"$VENV/bin/python" -c 'import imas_standard_names; print("ISN_MODULE=" + imas_standard_names.__file__)' >> "$LOG" 2>&1 || true

run_pytest() {
  cd "$TREEPATH" || { echo "EXIT=2"; return; }
  uv run --no-sync pytest -p no:cacheprovider --basetemp="$BT" "${TESTTARGET:-tests/standard_names/}" 2>&1
  echo "EXIT=$?"
}

# The arm proves the mount conditions it builds instead of asserting them.
fence_proof() {
  echo "# fence proof: findmnt /tmp -> $(findmnt -T /tmp -no TARGET,OPTIONS)"
  echo "# fence proof: findmnt $TMPDIR -> $(findmnt -T "$TMPDIR" -no TARGET,OPTIONS)"
  echo "# fence proof: findmnt /home -> $(findmnt -T /home -no TARGET,OPTIONS)"
  local out
  out=$(touch /tmp/.fence-proof 2>&1); echo "# fence proof: write /tmp rc=$? out=$out"
  out=$(touch "$TMPDIR/.fence-proof" 2>&1); echo "# fence proof: write $TMPDIR rc=$? out=$out"
  out=$(touch "$HOME/.local/share/iter-codex/logs/.fence-proof" 2>&1); echo "# fence proof: write CLI log dir rc=$? out=$out"
}

export SCRATCH_TREE=$TREEPATH TREEPATH SHADOW_PATH=$SHADOW VENV_PATH=$VENV
unshare -rm --propagation private bash -c '
  mount --make-rprivate /
  mount -t tmpfs -o size=1g tmpfs /tmp || exit 90
  mkdir -p /tmp/scratch
  mount -t tmpfs -o rw,size=4g tmpfs /tmp/scratch || exit 91
  mount -o remount,ro /tmp || exit 92
  export TMPDIR=/tmp/scratch
  BT=/tmp/scratch/basetemp
  export PYTHONPATH="$SHADOW_PATH:$SCRATCH_TREE"
  export UV_CACHE_DIR=/tmp/scratch/uv-cache
  export UV_PROJECT_ENVIRONMENT="$VENV_PATH"
  export PYTHONDONTWRITEBYTECODE=1
  export OMP_NUM_THREADS=1
  '"$(declare -f fence_proof run_pytest)"'
  fence_proof
  run_pytest
' >> "$LOG" 2>&1

tail -4 "$LOG"