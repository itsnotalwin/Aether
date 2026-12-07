# AETHER-X002 — HANDOFF

## State

X002 complete on branch `research/aether-x-001` (PR #2, unmerged by
instruction). All four frozen gates passed; see `RESULTS.md` for the
verdicts and `LIMITATIONS.md` for the caveats that travel with them.
Stage D PRRT (commit `13603cf...`) remains deprioritized; Stage E was
not executed. X001 is unchanged and its results are historical only.

## Recover / reproduce (R0, CPU only)

From `experiments/aether-x002/`:

- G0: `py -3 src/run_protocol_tests.py`
  (writes `results/protocol-tests.json`)
- G1+G2: `py -3 -u src/transitions.py`
  (writes `results/raw/g1_*`, `g2_*`, `results/aggregated/g1-g2-summary.json`)
- G3: `py -3 -u src/chains.py`
  (writes checkpoints, `results/raw/g3_*`,
  `results/aggregated/g3-summary.json`)
- Evidence dump: `py -3 src/extract_results.py`

Set `OMP_NUM_THREADS=1` / `MKL_NUM_THREADS=1` for single-thread runs
matching the recorded timings. Seeds 0/1/2 only; protocol frozen
before training (`PROTOCOL.md`, `EXPERIMENT-PLAN.md`).

## Layout

- `src/packet.py` — v2 wire format, codecs (fp32/int8/int4/discrete),
  explicit reject reasons.
- `src/worker.py` — separate-process module host (pipe frames).
- `src/transitions.py` — G1/G2; `src/chains.py` — G3 driver.
- `src/codebook.py`, `src/models2.py`, `src/tasks2.py`,
  `src/train2.py` — separated representation/weight RNG streams,
  perm32 + genuinely-different wrong-op control, local training only.
- `tests/` — 23 protocol tests (G0 gate).
- `results/` — raw per-transition/per-program JSON + aggregates +
  checkpoints with SHA-256 sidecars.

## Next-step candidates (not authorized by X002)

Any follow-on needs its own frozen plan. Honest gaps X002 leaves open:
held-out adapter evaluation on a larger state space; a pure
continuous-drift chain test without per-hop re-snap; socket-level
transport with loss/reordering; and any claim beyond finite-state
memorization. Do not escalate budgets before a mechanism gate passes.
