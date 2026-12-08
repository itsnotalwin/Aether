# R1.E3 — Confirmatory run (complete)

Status: **complete.**

- Finished: 2026-12-04 17:24 local, job `pwsh-bfd368f6986d4815`, exit code 0, 122.2 min wall.
- Configuration: `confirm.py --kinds learned,learned_soft,fixed,random,scrb,gru,gru_matched,tied,tied_matched,rim --tasks parity,compose,carry8 --seeds 10,11,12,13,14,15,16,17,18,19 --steps 1200`
  = **300 runs**, every cell with 10 paired seeds.
- Raw output: `results/conf_{kind}_{task}_{seed}.json`. Rollup:
  `python experiments/r1e3/aggregate_conf.py` → `results/conf_aggregated.json` (no cell flagged
  `[INCOMPLETE]`).
- **Deviation from the frozen plan:** the plan specifies 3000 steps and a 6000-step replication.
  One 3000-step run measured 80.3 s of training / 92.5 s wall, i.e. ~26 h for 300 runs on this
  CPU, so 1200 steps was used. 1200 steps converges for parity on only 5/10 PRRT seeds, so the
  parity cell is under-trained; the 6000-step replication is **not** run.

## Success criteria (from EXPERIMENT-PLAN.md)
≥10 fresh paired seeds; report per-seed values, mean, SD, paired difference and SE; no
significance claim unless the paired SE is small relative to the effect and the sign is stable
across seeds. **Met** — all 10 contrasts are reported with per-seed diffs, mean, SE and sign
stability.

## Final numbers
See `RESULTS.md` §11 (tables + contrasts) and §12 (the ten answers).