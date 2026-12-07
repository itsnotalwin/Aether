# AETHER-X003 — context

Compositional generalization and scalable neural interfaces. Successor to
X002 (`../aether-x002/`, verified baseline `1d73c2b`): X002 proved reliable
finite-state interoperability over **exhaustively trained** transitions.
X003 asks whether independently trained modules generalize to **state
combinations never seen in training**, and whether continuous
(non-snapping) communication survives long chains.

**Status:** COMPLETE — Phase E gate failed for every architecture, so
Phases F/G were not run (see `RESULTS.md`).
Phases: A protocol fixes → B continuous drift → C/D benchmark +
architectures → E single-step gate → F chains / G replacement (gated; not run).

## Layout
- `EXPERIMENT-PLAN.md` — frozen task, splits, thresholds, budgets (do not edit thresholds post-hoc).
- `PROTOCOL3.md` — X003 protocol deltas vs X002 v2 (frame limits, counters, timeouts, CRC note).
- `src/reasons.py` — shared machine-readable rejection-reason table (A2 fix).
- `src/packet3.py` — X002 packet codec + frame-size limit + counter validation.
- `src/worker3.py` — separate-process worker with fixed rejection handler (A1 fix).
- `src/chains3.py` — bytes-only chain driver with bidirectional byte accounting.
- `src/continuous.py` — Phase B free-running drift evaluation on X002 checkpoints.
- `src/regops.py` — frozen 8-op register benchmark + primary reference solver.
- `src/regops_alt.py` — independently implemented cross-check solver (scoring/verification only).
- `src/splits3.py` — frozen train/validation/test partition of the 1,024 combinations.
- `src/codecs3.py` — D1/D2/D3 representations and D4/D5 baselines.
- `src/gate_e.py` — Phase E single-step generalization gate (3 seeds).
- `scripts/verify_files.py` — local + remote-commit deliverable verification.
- `tests/` — protocol and benchmark regressions incl. malformed-through-worker tests.
- `results/raw/`, `results/aggregated/`, `results/splits.json`.

## How to run
```sh
cd experiments/aether-x003
py -3 -m unittest discover -s tests -v     # Phase A protocol gate
py -3 src/continuous.py                    # Phase B (uses X002 checkpoints, no retraining)
py -3 src/gate_e.py                        # Phase E (only after C/D implemented)
```

## Hard constraints
R0 strict; CPU only; 1 thread; 3 seeds; thresholds frozen pre-training.
Receiver reconstructs input from packet bytes + declared local resources
only. Reference solver is scoring-side only. X002 evidence preserved
unchanged; do not merge PR #2; do not resume PRRT or launch Stage E.
