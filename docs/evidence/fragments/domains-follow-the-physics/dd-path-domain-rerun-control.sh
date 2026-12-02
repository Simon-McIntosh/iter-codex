#!/usr/bin/env bash
# Run the planted control for the narrowed path-domain rerun on a disposable
# Neo4j, so the live graph is never in scope.
#
# The script starts a throwaway Neo4j within its scratch directory, plants a
# path carrying a removed value and a path carrying an unchanged domain, runs
# the control test in tests/graph/test_dd_path_domain_rerun.py against that
# graph, and tears the container down. Output goes to stdout; the caller keeps
# it as the control's log.
#
#   bash dd-path-domain-rerun-control.sh > control.log 2>&1
#
# Exit status is pytest's, so a skipped or failed control reddens the log.
set -u

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)
PORT=${DTP_PORT:-17688}
SCRATCH=${TMPDIR:-/tmp}/dtp-disposable-$PORT
SIF=${DTP_SIF:-/home/ITER/mcintos/apptainer/neo4j_2026.01.4-community.sif}
URI="bolt://127.0.0.1:$PORT"

rm -rf "$SCRATCH"
mkdir -p "$SCRATCH"/{conf,data,logs,import,plugins,run}
cat > "$SCRATCH/conf/neo4j.conf" <<EOF
server.directories.data=$SCRATCH/data
server.directories.logs=$SCRATCH/logs
server.directories.import=$SCRATCH/import
server.directories.plugins=$SCRATCH/plugins
server.directories.run=$SCRATCH/run
initial.dbms.default_database=neo4j
server.bolt.listen_address=127.0.0.1:$PORT
server.bolt.advertised_address=127.0.0.1:$PORT
server.http.enabled=false
server.https.enabled=false
dbms.security.auth_enabled=false
server.memory.heap.initial_size=512m
server.memory.heap.max_size=1g
server.memory.pagecache.size=512m
EOF

echo "# disposable graph: $URI (scratch $SCRATCH)"
NEO4J_CONF="$SCRATCH/conf" apptainer exec --bind "$SCRATCH:$SCRATCH" \
    "$SIF" /var/lib/neo4j/bin/neo4j console > "$SCRATCH/console.log" 2>&1 &
CONTAINER_PID=$!
trap 'kill "$CONTAINER_PID" 2>/dev/null; wait "$CONTAINER_PID" 2>/dev/null' EXIT

ready=0
for _ in $(seq 1 120); do
    if python3 -c "import socket,sys; s=socket.socket(); s.settimeout(1); sys.exit(0 if s.connect_ex(('127.0.0.1',$PORT))==0 else 1)"; then
        ready=1
        break
    fi
    sleep 1
done
if [ "$ready" -ne 1 ]; then
    echo "disposable Neo4j did not open $PORT" >&2
    tail -20 "$SCRATCH/console.log" >&2
    exit 2
fi

cd "$REPO" || exit 2
DTP_DISPOSABLE_URI="$URI" UV_PROJECT_ENVIRONMENT=/home/ITER/mcintos/Code/imas-codex/.venv \
    PYTHONPATH="$REPO" uv run --no-sync pytest -p no:cacheprovider \
    -m graph tests/graph/test_dd_path_domain_rerun.py -v