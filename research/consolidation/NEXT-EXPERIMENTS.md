# Next Experiments (ranked, NOT executed — 2026-12-07)

No training was run in this consolidation pass. Each experiment below is a proposal with entry gates; do not start B–F until A passes.

## A. R1.E4 executable pipeline + defect fixes (BLOCKS ALL)

- Define per-step token-ID semantics for deterministic routing; fix `models.py:150` (`token[:,0]` first-token bug) and the float-embedding modulo in `_route` (`models.py:111`).
- Persist independent data-generator RNG state in checkpoints (`runner.py` currently saves global torch RNG only; tasks consume caller generators, `tasks.py:64-69`).
- Build the training/validation loop (`run_one` currently takes a caller `work_fn`; `src/` has no trainer).
- Reconcile Stage-B shortcut gate (`perm_s3`, `carry_chain` rejected) vs plan text; freeze Stage-C config in writing.
- Exit criteria: train→eval→checkpoint→resume→eval reproduces identical results on a clean machine; 36 existing tests still pass.

## B. Corrected paired screening in R1.E4

- Design: seeds 0,1,2; width 16; 400 steps; architectures: learned soft-soft, corrected fixed, deterministic-token-fixed, random, tied1, tied2, param-matched GRU.
- Tasks: `perm_s3`, `registers2`, `routing` (drop `carry_chain` or fix its shortcut first).
- Pre-register: 5 pp minimum effect; param tolerance ±5%; inference MAC tolerance ±10%; frozen decision rule (beat `gru_matched`/`tied_matched` beyond paired uncertainty on ≥1 OOD metric, or the 25%-removal clause).
- Purpose: does PRRT's compose-only win survive corrected inference, matched hops, and valid order-sensitive tasks?

## C. X002 genuine bytes-only channel

- Implement serialize → deserialize into a **fresh** receiver object; no shared tensor or codebook object may cross the boundary (codebook may be transmitted as bytes and rebuilt).
- Exhaustive transition validation: all 32 states × ops, exact-match required before accuracy runs.
- Widen or bound packet header fields (`op_id`/`step` currently 1 byte, wrap at 255).
- Exit criteria: byte-only L1 accuracy equals in-process accuracy for the same checkpoint.

## D. Correct same-convention replacement (X001 orig. H5)

- Frozen shared codebook; replacement module trained independently under that codebook; codecs/`repr_id` stay with the **receiver** (current code copies them with the donor, `runner.py:150-187`).
- Wrong-permutation control must train on a genuinely different permutation with matched budget (current control reuses deterministic `perm32`, seed 888).
- Report L1–L128 deltas vs original H5 thresholds (≤2 pp at L8, ≤5 pp at L32); never L1-only aggregation.

## E. Discrete vs continuous long-chain stability (under C)

- INT8/INT4/discrete/FP32 at L64/L128 through the byte-only channel; snap allowed only if declared as receiver protocol and its cost (codebook bytes, compute) is counted.
- Purpose: test whether discrete stability survives without the live shared codebook object.

## F. Generalization beyond finite-state memorization

- Held-out widths, graphs, and programs; R1.E4 independent reference solvers; held-out split discipline frozen before runs.
- Only after A–E; current tasks measure memorized finite-state composition, not generalization.

## Required evidence for any future superiority claim (must-have)

Frozen protocol + fresh paired seeds; per-seed results with paired CIs/effect sizes; matched params **and** inference MACs; convergence/failure counts; clean-machine reproduction.

Optional (not required): SCRB-ACT tuning, RIM-inspired variants, X001 E7, 6,000-step replication.
