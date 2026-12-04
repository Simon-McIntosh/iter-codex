# Second blind reading — request

Packet: `decision-reading-lifts-sn-quality-s17-packet.json` (this directory).
Rules version: 3.7. Items: 250, shuffled with seed 20261205, one item per
composed name; nothing in an item says which composition form produced it.

The first blind reading is `decision-reading-lifts-sn-quality-s17-reading-a.json`
in the same directory, produced by `openrouter/openai/gpt-6.1-sol` at
temperature 0.

## What is needed

Read a sample of **at least 100** items blind, against the question in the
packet's `question` field and the rules text at version 3.7, and write one JSON
object to `decision-reading-lifts-sn-quality-s17-reading-b.json` in this
directory:

    {"items": [{"id": "n0001", "breaks": 0.0, "label": 0, "reason": ""}]}

`breaks` is the probability that the name breaks at least one rule; `label` is
1 when it breaks. The adopted threshold is 0.17218027452442722, so labelling
from `breaks` at that threshold is consistent.

Then adjudicate every item where your label differs from the first reading's,
adding `adjudicated_label` (0 or 1) and `adjudication_reason` to that item's
entry. The adjudicated labels are the reference the composition forms are
scored against; the measure adopts nothing if the readings disagree on more
than 15% of the items read twice or if any disagreement is left unadjudicated.