"""Draw the twenty-verdict sample from the sealed audit record.

The population is the committed record's member list, sorted, and the draw is
one call to ``random.Random(SEED).sample``, so the sample is reproducible from
the record and the seed alone. The payload names each drawn member, its sealed
verdict and defect classes, and its text digest; the packet text for each
member is the candidate text the audit read, which the packet builder emits.

Run from the fragment directory; the payload is written beside the record.
"""

import json
import random
from pathlib import Path

SEED = 2026111707
SIZE = 20
HERE = Path(__file__).resolve().parent
RECORD = HERE / "group-audits" / "equilibrium.json"
OUT = HERE / "sample-verdicts.json"


def main() -> int:
    record = json.loads(RECORD.read_text(encoding="utf-8"))
    members = {member["name"]: member for member in record["members"]}
    drawn = sorted(random.Random(SEED).sample(sorted(members), SIZE))
    payload = {
        "seed": SEED,
        "size": SIZE,
        "population": len(members),
        "group": record["group"],
        "read_at": record["read_at"],
        "members": [
            {
                "index": index,
                "name": name,
                "verdict": members[name]["verdict"],
                "defects": members[name]["defects"],
                "text_sha256": members[name]["text_sha256"],
            }
            for index, name in enumerate(drawn, start=1)
        ],
    }
    OUT.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {OUT.name}: {len(drawn)} of {len(members)} members, seed {SEED}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
