#!/bin/bash
# Run the writer preflight against each recorded control and write one record of
# what each returned, with its exit status and the log that holds its output.
# The preflight must refuse when it cannot read a probe and when another writer
# is live, and pass only when it read every probe and found no other writer.
set -u
WORK="$(cd "$(dirname "$0")" && pwd)"
PY=/home/ITER/mcintos/Code/imas-codex/.venv/bin/python
TSV="$WORK/preflight-controls.tsv"
: >"$TSV"
for case in writer:controls/live-writer.json \
            not-writer:controls/live-not-writer.json \
            live-empty:controls/live-empty.json \
            live-unreadable-row:controls/live-unreadable-row.json \
            live-missing-file:controls/live-missing-file.json; do
  name="${case%%:*}"
  path="${case#*:}"
  log="$WORK/gate-logs/preflight-control-${name}.log"
  ( cd "$WORK" && "$PY" preflight-writers.py --live-json "$path" ) >"$log" 2>&1
  code=$?
  printf '%s\t%s\t%s\t%s\n' "$name" "$path" "$code" "$(basename "$log")" >>"$TSV"
done

"$PY" - "$WORK" <<'PY'
import json
import pathlib
import sys

work = pathlib.Path(sys.argv[1])
expected = {
    "writer": False,
    "not-writer": True,
    "live-empty": False,
    "live-unreadable-row": False,
    "live-missing-file": False,
}
rows = []
for line in (work / "preflight-controls.tsv").read_text().splitlines():
    name, path, code, log = line.split("\t")
    verdict = (work / "gate-logs" / log).read_text().strip().splitlines()[-1]
    rows.append(
        {
            "case": name,
            "command": f"python work/preflight-writers.py --live-json {path}",
            "exit": int(code),
            "verdict": verdict,
            "log": f"work/gate-logs/{log}",
        }
    )
bad = [r for r in rows if (r["exit"] == 0) is not expected[r["case"]]]
(work / "preflight-controls.json").write_text(json.dumps(rows, indent=1) + "\n")
print(json.dumps(rows, indent=1))
print("unexpected:", json.dumps(bad))
raise SystemExit(1 if bad else 0)
PY
echo "CONTROLS_EXIT=$?"