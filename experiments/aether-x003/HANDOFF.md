# AETHER-X003 — HANDOFF

## State of the branch

Branch: `research/aether-x-001`. X002 baseline
`1d73c2b54237efac38efa5a3b01bd7646b6544f3` is preserved; X003 lives entirely
under `experiments/aether-x003/` in this commit. PR #2 is updated with this
commit and **must not be merged** by this handoff. PRRT was not resumed and
Stage E was not launched.

## Gate outcomes

| phase | outcome |
|---|---|
| A protocol fixes | PASS — `loop_step` and `REASONS` defects fixed; malformed packets tested through the real worker; frame/counter/timeout limits; round-trip accounting; CRC non-authentication documented |
| B continuous drift | Free-running FP32/INT8/INT4 all collapse without per-hop snapping; snap + discrete perfect to L1024 |
| C benchmark | PASS — independent solvers agree on all 8,192 transitions; frozen 640/192/192 split; every register value trained |
| D architectures | D1 full-state, D2 factored, D3 learned-factored (joint), D4 joint baseline, D5 symbolic — implemented and cost-counted |
| E generalization gate | **FAIL for every neural architecture** (best held-out min: D3 0.7493, D2 0.7305; threshold 0.90) |
| F generalized chains | NOT RUN — blocked by Phase E gate |
| G module replacement generalization | NOT RUN — blocked by Phase E gate |

## Why E failed

Seen accuracy is essentially solved for D1–D3 (≈0.994–0.998), so the failure
is transfer, not fitting. D1 (independent vector per combination) is at
chance on unseen combinations. Factored D2/D3 transfer perfectly on
INC_A/DEC_A/INC_B/DEC_B/SWAP (1.000 validation) but fail on cross-register
modular addition (ADD_B_TO_A / ADD_A_TO_B ≈0.024–0.026 validation complete;
the computed register is wrong almost always). COND_INC is intermediate
(D2 ≈0.846, D3 ≈0.969). D4 (shared conventional net) fails both seen fitting
(≈0.722) and held-out (≈0.688) and shows the same addition failure pattern.

## Evidence map

- Frozen protocol: `EXPERIMENT-PLAN.md`, `PROTOCOL3.md`, `CONTEXT.md`
- Protocol fixes: `src/reasons.py`, `src/packet3.py`, `src/worker3.py`,
  `src/chains3.py`; copied X002 bases `src/packet.py`, `src/codebook.py`,
  `src/models2.py`, `src/tasks2.py`, `src/train2.py`
- Phase B: `src/continuous.py`, `results/raw/b_seed*_*.json`,
  `results/aggregated/phaseB-summary.json`
- Phase C: `src/regops.py`, `src/regops_alt.py`, `src/splits3.py`,
  `results/splits.json`
- Phase D/E: `src/codecs3.py`, `src/gate_e.py`,
  `results/raw/phaseE_seed{0,1,2}.json`,
  `results/aggregated/phaseE-summary.json`,
  `results/aggregated/resources.json`
- Tests: `tests/test_protocol3.py`, `tests/test_benchmark3.py` (24 tests)
- Verification: `scripts/verify_files.py`
- Narrative: `RESULTS.md`, `LIMITATIONS.md`

## Reproduce

```sh
cd experiments/aether-x003
py -3 -m unittest discover -s tests -v   # 24 tests
py -3 src/continuous.py                  # Phase B (~140 s)
py -3 src/gate_e.py                      # Phase E (~7-8 min CPU)
py -3 scripts/verify_files.py --remote-ref origin/research/aether-x-001
```

## Remote verification

Filled after push: remote head SHA and `verify_files.py --remote-ref` result
are recorded in the PR #2 update comment for this commit. (Local pre-push run:
all required files exist; see PR comment for the remote-tree check.)

## Explicit non-actions

- PR #2 not merged.
- PRRT training not resumed.
- Stage E not launched.
- X002 source/results unchanged.
- No post-hoc budget escalation: the frozen 3,000-step budget and
  ≥95%/≥90% per-seed-minimum gate were kept after the failure was observed.

## Suggested next step (requires new frozen plan)

Do not simply train longer. The informative failure is geometric/algorithmic:
random factored codewords make copy-like ops trivially compositional but give
modular addition no extrapolatable structure. A successor experiment should
pre-register one targeted change (arithmetic-aware register geometry, a
value-classification loss, or an explicit pair-interaction inductive bias)
and re-freeze thresholds before training.
