# R1.E3 — Confirmatory pilot (incomplete)

Status: **incomplete / not executed to completion.** Do not treat as confirmatory evidence.

- Launched: 2026-12-04 ~04:26 local, job `pwsh-bd54bb042ed34d28`.
- Configuration: `confirm.py --seeds 10,11,12,13,14 --steps 2000`, 10 kinds × 8 tasks × 5
  seeds = 400 runs.
- Progress at interruption: **31/400** runs written (through `conf_learned_multop_10.json`).
- The job did not survive the session gap (no background jobs remain). The 31 JSON files are
  valid and reproducible but are **not** a complete paired design and are **excluded** from
  every conclusion in `RESULTS.md`, `CONTRIBUTION.md`, and `HANDOFF.md`.

## Why this file exists
`EXPERIMENT-PLAN.md` freezes the confirmatory protocol; `confirm.py` implements it. Neither has
been run to completion. This file records that fact explicitly so a later reader cannot mistake
the pilot for the planned confirmatory comparison.

## To finish it
```bash
python experiments/r1e3/confirm.py --seeds 10,11,12,13,14 --steps 2000
python experiments/r1e3/confirm.py --seeds 10,11,12,13,14,15,16,17,18,19 --steps 6000
```
`confirm.py` skips existing JSON files, so the 31 pilot runs are reused, not recomputed.

## Success criteria (unchanged, from EXPERIMENT-PLAN.md)
≥10 fresh paired seeds; report per-seed values, mean, SD, paired difference and SE; no
significance claim unless the paired SE is small relative to the effect and the sign is stable
across seeds.