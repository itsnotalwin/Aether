# R1.E4 Summary — Corrected Infrastructure

**Branch:** `research/deepseek-aether-001`
**Commit:** `de419e8` (R1.E4 corrected models + tests)
**Status:** Validation gates complete; no training runs executed

## What Was Corrected

R1.E4 is a corrective revision of R1.E3. All 8 documented defects from R1.E3 have been fixed:

| Defect | R1.E3 Location | R1.E4 Fix |
|---|---|---|
| Learned routing train/inference mismatch | models.py:51-80 | Hard argmax selection at inference |
| Fixed routing visitation bug | models.py:65-68 | Mod 16 cyclic visitation |
| Module zero forced restoration | models.py:46 | Abstention with zero logits |
| RIM shared competition key | models.py:165 | Distinct mechanism queries |
| RIM shared state | models.py:184-185 | Independent latent/per-ex |
| SCRB halting no gradients | models.py:115-120 | ACT with proper halting gradient |
| SCRB no cell communication | models.py | Per-cell GRU with message passing |
| Runner filename-only reuse | run_grid.py:36-39 | Full canonical config hash |

## Validation Results

### Stage A — Regression Tests
- **36/36 tests pass** (16 model tests + 10 task tests + 10 runner tests)
- Test categories: routing semantics, hard STE gradients, inactive preservation, RIM behavior, SCRB halting, parameter counts, reference label generation, graph topology, held-out combinations, oracle routes, schema validation, duplicate detection, atomic writes, interruption safety, checkpoint roundtrip, resource accounting

### Stage B — Benchmark Validation
- 10 tasks with independent reference solvers
- All reference labels verified at 100% exact match
- Shortcut audits: order-independent predictors identified for perm_s3 and carry_chain (rejected as order-sensitive)
- All other tasks accepted as genuinely order-sensitive

## Current State

- **No training runs executed.** The protocol requires all regression tests to pass before substantive training.
- **Stage C screening not started.** Pending protocol freeze. Two defects remain open before any run: deterministic route passes the first token at every step (`models.py:150`; float-embedding modulo in `_route` `:111` is ill-typed), and checkpoints do not persist the independent data-generator RNG (global torch RNG only). No training loop exists in `src/` yet (`run_one` takes a caller `work_fn`). Shortcut gate rejects `perm_s3` + `carry_chain` as order-sensitive probes — reconcile HANDOFF table vs plan text before freezing Stage C.
- **Stage D/E/F not started.**

## Key Hypotheses (H1–H10)

See `experiments/r1e4/HYPOTHESES.md` for full definitions. Key questions:

1. Does corrected learned routing improve genuinely order-sensitive tasks?
2. Does routing outperform matched shared-weight recurrence?
3. Do soft/hard/soft-hard routing semantics differ in optimization?
4. Can learned routes correlate with operation families?
5. Can SCRB-ACT learn example-dependent depth?
6. Does simple shared-weight recurrence match SCRB?
7. Does a functional RIM-inspired control change conclusions?
8. Do accuracy and service availability need separate reporting?
9. Does sparse inference reduce module evaluations without reducing training cost?
10. Are effects robust across fresh seeds, budgets, and tasks?

## Missing Documentation

The following R1.E4 documents have not yet been written:
- ARCHITECTURE.md
- CONTRIBUTION.md
- LIMITATIONS.md
- RESULTS.md

These are noted as gaps in the R1.E4 HANDOFF.md.