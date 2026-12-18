# Benchmark Registry (2026-12-07)

## R1.E3 tasks (`experiments/r1e3/data.py`)

| Task | Target | Validity note |
|---|---|---|
| `parity` | XOR of input bits (registered task) | Valid; primary parity evidence |
| `compose` | length offset + zero-symbol count mod 6 (`data.py:50-57,169-173`) | **Confounded** — length/bag-computable; not genuinely order-sensitive. Re-test on R1.E4 tasks |
| `carry8` | 8-digit addition with carry | Valid; PRRT loses to matched GRU (−0.318 ± 0.026) |
| `modadd`, `state`, `resetfree`, `recall`, `multop`, `graph` | Exploratory grid only (800 steps) | `graph` degenerate (majority = 1.0); `modadd`/`multop` unsolved by all (best 0.102 vs majority 0.116) |

## R1.E4 tasks (`experiments/r1e4/src/tasks.py`, 400 steps, independent reference solvers)

10 tasks verified at 100% exact match vs independent solvers (Stage B). Two order-sensitive probes are rejected by the shortcut gate: `perm_s3` and `carry_chain` (see HANDOFF shortcut table vs plan text — reconcile before Stage C). Remaining candidates include `registers2`, `routing`. Tasks use caller-supplied `torch.Generator` (`tasks.py:64-69`) — checkpointing must persist generator state (currently does not; REPRODUCIBILITY-AUDIT.md).

## AETHER-X001 tasks (`experiments/aether-x001/`)

| Task | Use |
|---|---|
| `perm32` | E1–E6 primary: deterministic permutation composition, seed 888 |
| `affine32` | E2 secondary |
| `cond32`, `reg64` | E8 (conditional / register tasks) |

Evaluation lengths: L1/L4/L8/L16/L32/L64/L128. Aggregates for E4 report **L1 only** (`e4_summary.json`: baseline_L1/replaced_L1/delta_L1); raw records show wrong_perm/incompatible collapse at L≥4.

## Metrics and protocols

- R1.E3: accuracy at L32/L128 per seed; paired contrasts with ± uncertainty and sign-stability; convergence counted at 1,200 steps (5/10 seeds fully converge).
- X001: accuracy by length; packet bytes incl. 9-byte header (`e5_summary.json`); snap correction ON for E3/E4 evals (`runner.py` `snap=True`), codebook argmax snap in `_channel`.
- Frozen rule (R1.E3 HYPOTHESES.md): ≥10 fresh paired seeds, matched params **and** inference compute; claim requires beating `gru_matched`/`tied_matched` beyond paired uncertainty on ≥1 OOD metric, or <10 pt loss under 25% removal while baseline loses more.
