# Bake-off for the second name-reader seat

## Goal

Two or three model families, other than the current local chat reader, are
measured as the second name reader on the same populations §26 used. The
record names the best candidate for the seat, if any meets the floor.

## Why

§26 calibrated both name readers at rules 3.13. The adopted whole-rule reader
meets the detection floor: 16 of 17 real defects with 0 of 13 conforming
controls flagged. The local chat reader (seat `sn-name-reading`,
deepseek-v4.1-flash) catches 10 of 17 at its fitted bar, and at most 13 of 17
at any bar that keeps false alarms at 2 or fewer. Its scores take only nine
distinct values. The second reader is the other vote in two-reader rulings,
so a weak second reader sends cases to the lead as disagreements. The lead
chose to measure alternatives before any seat change. The populations and the
procedure are in
`docs/evidence/fragments/decision-reading-lifts-sn-quality/both-readers-calibrated.json`.

## Done when

- Each candidate is read through the repository's own reader-measurement
  procedure, the same one §26 used to fit its bar. The candidates are two or
  three model families reachable through the configured LLM routes, none of
  them deepseek. Each is read at rules version 3.13, on the same question
  hash §26 recorded, over the same populations:
  - the 30 floor controls (17 defects and 13 conforming);
  - the 24 NC-8 cases;
  - the 314-name fresh sample.
- For each candidate,
  `docs/evidence/fragments/decision-reading-lifts-sn-quality/chat-reader-bakeoff.json`
  records:
  - the model, its fitted bar and its number of distinct scores;
  - its detections out of 17 and false alarms out of 13 at that bar;
  - its best detections at 2 false alarms or fewer;
  - its NC-8 agreement;
  - its agreement with the adopted reader on the 314 names, with a Wilson
    95% interval;
  - its actual spend.
- The current chat reader appears in the same table from §26's record, as
  the reference row.
- The record names the best candidate: the one that meets the floor (at
  least 15 of 17 with at most 2 of 13) and agrees most with the adopted
  reader. If none meets the floor, it says so plainly.
- Spend is at most USD 5 in total, and the record states the actual figure.
  Do not change any seat in `pyproject.toml`; the seat decision returns to
  the lead with this record.
- Heavy reading runs on `all_debug` through
  `env -u SLURM_JOB_ID -u SLURM_JOBID sbatch --partition=all_debug`, with logs
  on GPFS.

## Scope

- Write paths are the record above, a short HTML page beside it
  (`chat-reader-bakeoff.html`), and any script that produces them under the
  same directory.
- No graph writes. No rules-file or pipeline change.
