#!/bin/bash
# One attribution arm of tests/standard_names, reconstructed inside a private
# mount namespace. Every arm differs from the base arm in exactly one factor:
#   tree   checkout | archive          (measurement-tree factor)
#   tmp    ro | rw                     (the fence's read-only /tmp)
#   home   ro | rw                     (the fence's read-only /home)
#   isn    pinned | current            (the ISN vocabulary revision factor)
#
# usage: run_arm.sh <arm> <tree> <tmp> <home> <isn> [revision]
set -u

ARM=${1:?arm}
TREE=${2:?tree}
TMPMODE=${3:?tmp}
HOMEMODE=${4:?home}
ISNMODE=${5:?isn}
REV=${6:-HEAD}

export WT=/home/ITER/mcintos/Code/.reckon-worktrees/imas-codex-c994bf55fb01/8e101d1f-e306-47cb-a56a-48cba5e5c742/the-shared-suite-failures-are-explained-s1
export VENV=/home/ITER/mcintos/Code/imas-codex/.venv
export RUN=/home/ITER/mcintos/.config/reckon/crew/runs/r-20261201T033254456022-the-shared-suite-failures-are-explained-s1
export ISN=/home/ITER/mcintos/Code/imas-standard-names
export SCRATCH=$RUN/arms/scratch/$ARM
export LOG=$RUN/arms/logs/$ARM.log
rm -rf "$SCRATCH"
mkdir -p "$SCRATCH" "$RUN/arms/logs"

SHA=$(git -C "$WT" rev-parse "$REV") || { echo "cannot resolve $REV" >&2; exit 2; }

export TREEPATH
if [ "$TREE" = archive ]; then
  TREEPATH=$SCRATCH/tree
  mkdir -p "$TREEPATH"
  ( cd "$WT" && git archive "$SHA" ) | tar -x -C "$TREEPATH"
  # gitignored generated modules are absent from an archive; copy the checkout's.
  for f in iter_codex/graph/models.py iter_codex/graph/dd_models.py \
           iter_codex/config/models.py iter_codex/graph/schema_context_data.py \
           agents/schema-reference.md; do
    mkdir -p "$TREEPATH/$(dirname "$f")"
    if [ -e "$WT/$f" ]; then cp -n "$WT/$f" "$TREEPATH/$f"; fi
  done
elif [ "$TREE" = checkout ]; then
  TREEPATH=$WT
else
  echo "bad tree $TREE" >&2; exit 1
fi

if [ "$ISNMODE" = pinned ]; then
  SHADOW=$SCRATCH/isn-shadow
  mkdir -p "$SHADOW"
  cp -r "$ISN/imas_standard_names" "$SHADOW/"
  git -C "$ISN" show '7eaf707^:imas_standard_names/grammar/vocabularies/physics_domains.yml' \
    > "$SHADOW/imas_standard_names/grammar/vocabularies/physics_domains.yml"
  export PYTHONPATH=$SHADOW:$TREEPATH
  ISNLABEL="pinned-vocab-only(7eaf707^)"
elif [ "$ISNMODE" = faithful ]; then
  SHADOW=$RUN/arms/isn-faithful-7eaf707-pre
  [ -d "$SHADOW/imas_standard_names" ] || { echo "faithful shadow missing" >&2; exit 2; }
  export PYTHONPATH=$SHADOW:$TREEPATH
  ISNLABEL="faithful(7eaf707^)"
elif [ "$ISNMODE" = current ]; then
  export PYTHONPATH=$TREEPATH
  ISNLABEL="current"
else
  echo "bad isn $ISNMODE" >&2; exit 1
fi

export UV_CACHE_DIR=$SCRATCH/uv-cache
export UV_PROJECT_ENVIRONMENT=$VENV
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1
export TARGET=${TESTTARGET:-tests/standard_names/}

{
  # The revision, tree and command lead, because a gate-log audit reads a log's
  # revision from its first recorded line.
  echo "# revision: $SHA tree=$TREE @ $TREEPATH command=cd $TREEPATH && UV_PROJECT_ENVIRONMENT=$VENV PYTHONPATH=$PYTHONPATH uv run --no-sync pytest -p no:cacheprovider $TARGET"
  echo "# arm:            $ARM"
  echo "# fence:          tmp=$TMPMODE home=$HOMEMODE isn=$ISNLABEL"
  echo "# host:           $(hostname -s) job=${SLURM_JOB_ID:-none}"
} > "$LOG"

cd "$TREEPATH" || exit 2
"$VENV/bin/python" -c 'import os, iter_codex; print("ITER_MODULE=" + iter_codex.__file__); print("CWD=" + os.getcwd())' >> "$LOG" 2>&2 || true
# What the submitted job itself provides, before the arm rebuilds anything: the
# reconstructed fence is only meaningful against these facts.
{
  if touch /tmp/.arm-probe 2>/dev/null; then echo "# job /tmp: writable"; else echo "# job /tmp: read-only"; fi
  rm -f /tmp/.arm-probe
  echo "# job TMPDIR=${TMPDIR:-unset} (writable: $(touch "${TMPDIR:-/tmp}/.arm-probe" 2>/dev/null && echo yes || echo no))"
  rm -f "${TMPDIR:-/tmp}/.arm-probe"
  echo "# job /home: $(touch "$HOME/.arm-probe" 2>/dev/null && echo writable || echo read-only)"
  rm -f "$HOME/.arm-probe"
} >> "$LOG" 2>&1
"$VENV/bin/python" -c 'import imas_standard_names; print("ISN_MODULE=" + imas_standard_names.__file__)' >> "$LOG" 2>&1 || true

run_pytest() {
  cd "$TREEPATH" || { echo "EXIT=2"; return; }
  uv run --no-sync pytest -p no:cacheprovider --basetemp="$BT" "$TARGET" 2>&1
  echo "EXIT=$?"
}

# The arm proves the mount conditions it builds instead of asserting them: each
# claim in the header is printed with the output behind it.
fence_proof() {
  echo "# fence proof: findmnt /tmp -> $(findmnt -T /tmp -no TARGET,OPTIONS)"
  echo "# fence proof: findmnt $TMPDIR -> $(findmnt -T "$TMPDIR" -no TARGET,OPTIONS)"
  echo "# fence proof: findmnt /home -> $(findmnt -T /home -no TARGET,OPTIONS)"
  local out
  out=$(touch /tmp/.fence-proof 2>&1); echo "# fence proof: write /tmp rc=$? out=$out"
  out=$(touch "$TMPDIR/.fence-proof" 2>&1); echo "# fence proof: write $TMPDIR rc=$? out=$out"
  echo "# fence proof: $TMPDIR holds: $(ls -1 "$TMPDIR" 2>/dev/null | tr '\n' ' ')"
  # mkdir -p succeeds on a directory that already exists even under a read-only
  # mount, so the CLI log directory is proven by writing a file into it.
  out=$(touch "$HOME/.local/share/iter-codex/logs/.fence-proof" 2>&1); echo "# fence proof: write CLI log dir rc=$? out=$out"
}

if [ "$TMPMODE" = ro ]; then
  export HOME_HINT=$HOMEMODE
  export homedir=$SCRATCH/home
  export ovllower=$SCRATCH/home-overlay-lower
  export ovlupper=$SCRATCH/home-overlay-upper ovlwork=$SCRATCH/home-overlay-work
  unshare -rm --propagation private bash -c '
    mount --make-rprivate /
    mount -t tmpfs -o size=1g tmpfs /tmp || exit 90
    mkdir -p /tmp/scratch
    mount -t tmpfs -o rw,size=4g tmpfs /tmp/scratch || exit 91
    mount -o remount,ro /tmp || exit 92
    export TMPDIR=/tmp/scratch
    BT=/tmp/scratch/basetemp
    if [ "${HOME_HINT:-ro}" = rw ]; then
      export HOME="$homedir"; mkdir -p "$HOME"
    elif [ "${HOME_HINT:-ro}" = logdir ]; then
      # The real $HOME stays read-only; only the CLI log directory is writable.
      # This isolates the one path the failing arm names, with home contents
      # unchanged.
      mkdir -p "$HOME/.local/share/iter-codex/logs" || exit 95
      mount -t tmpfs -o size=256m tmpfs "$HOME/.local/share/iter-codex/logs" || exit 96
    elif [ "${HOME_HINT:-ro}" = ovl ]; then
      # Same $HOME contents, writable: an overlay whose upper layer is scratch,
      # so the only changed factor is the read-only /home mount. The lower layer
      # is a bind of $HOME at another path, because a layer cannot be the
      # directory the overlay is mounted on.
      mkdir -p "$ovllower" "$ovlupper" "$ovlwork"
      mount --bind "$HOME" "$ovllower" || exit 93
      mount -t overlay overlay -o "lowerdir=$ovllower,upperdir=$ovlupper,workdir=$ovlwork" "$HOME" || exit 94
    fi
    '"$(declare -f fence_proof run_pytest)"'
    fence_proof
    run_pytest
  ' >> "$LOG" 2>&1
else
  export TMPDIR=$SCRATCH/tmp; mkdir -p "$TMPDIR"; BT=$SCRATCH/basetemp
  if [ "$HOMEMODE" = rw ]; then export HOME=$SCRATCH/home; mkdir -p "$HOME"; fi
  { fence_proof; run_pytest; } >> "$LOG" 2>&1
fi

tail -4 "$LOG"