"""Draw the twenty-verdict sample from the sealed audit record.

The population is the committed record's member list, sorted, and the draw is
one call to ``random.Random(SEED).sample``, so the sample is reproducible from
the record and the seed alone. Each drawn member is written with its sealed
verdict and defect classes, its text digest, and its frozen source packet
decoded from the sealed packet payload, so the lead reads the same text the
adjudicator read and nothing later.

Run from the fragment directory; the payload is written beside the record.
"""

import base64
import json
import random
import zlib
from pathlib import Path

SEED = 2026111707
SIZE = 20
HERE = Path(__file__).resolve().parent
RECORD = HERE / "group-audits" / "equilibrium.json"
SEALED = HERE / "equilibrium-readjudication.json"
OUT = HERE / "sample-verdicts.json"


def load_packets() -> dict[str, dict]:
    sealed = json.loads(SEALED.read_text(encoding="utf-8"))
    raw = zlib.decompress(base64.b85decode(sealed["packet_payload_zlib_base85"]))
    payload = json.loads(raw)
    pool = payload["text_pool"]
    return {
        packet["id"]: {
            "source_paths": packet["source_paths"],
            "text": [pool[index] for index in packet["text_lines"]],
        }
        for packet in payload["packets"]
    }


def main() -> int:
    record = json.loads(RECORD.read_text(encoding="utf-8"))
    members = {member["name"]: member for member in record["members"]}
    packets = load_packets()
    drawn = sorted(random.Random(SEED).sample(sorted(members), SIZE))
    payload = {
        "seed": SEED,
        "size": SIZE,
        "population": len(members),
        "group": record["group"],
        "read_at": record["read_at"],
        "packet_source": SEALED.name,
        "members": [
            {
                "index": index,
                "name": name,
                "verdict": members[name]["verdict"],
                "defects": members[name]["defects"],
                "text_sha256": members[name]["text_sha256"],
                "source_paths": packets[name]["source_paths"],
                "packet": packets[name]["text"],
            }
            for index, name in enumerate(drawn, start=1)
        ],
    }
    OUT.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {OUT.name}: {len(drawn)} of {len(members)} members, seed {SEED}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
