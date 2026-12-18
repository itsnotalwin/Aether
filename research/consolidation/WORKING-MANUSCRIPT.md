# AETHER — corrected scientific record (2026-12-07, consolidation-001)

## What this is

A documentation-only reconciliation of R1.E0 → R1.E4 and AETHER-X001, verified against source code, raw JSON, and aggregates. No new training was run. Claims below replace earlier summaries where they conflict.

## Headline corrections (see CLAIM-EVIDENCE-MATRIX.md for full matrix)

1. **R1.E3 300 runs are exploratory follow-up at 1,200 steps, not completed confirmatory research.** The frozen plan specified 3,000 steps and a 6,000-step replication (`experiments/r1e3/RESULTS.md:128-135`: one 3,000-step run ≈26 h for 300 runs; only 5/10 seeds converge at 1,200). Every `conf_*` record carries `"status": "exploratory"`.
2. **SCRB's parity advantage did not reproduce on fresh seeds.** Exploratory (800 steps, seeds 0–4): SCRB L32 = 0.999. Follow-up (1,200 steps, seeds 10–19): SCRB L32 = 0.854, bimodal `[1,1,0.52,1,1,1,1,0.50,1,0.52]`; SCRB − `gru_matched` = −0.146 ± 0.074 (stable, negative). `gru_matched` = 1.000, `tied` = 0.985.
3. **PRRT (learned routing) has no general advantage.** At 1,200 steps: parity 0.657, compose 0.427, carry8 0.184. vs `gru_matched` (14.6–14.9k params): parity −0.343 ± 0.075, carry8 −0.318 ± 0.026 (both stable losses), compose +0.277 ± 0.008 (stable win). Learned vs fixed is sign-MIXED on all three tasks. The compose win is the only stable positive signal and remains unexplained/confounded (see §4 in manuscript).
4. **Cause of PRRT underperformance is not established.** Representation incompatibility is one hypothesis among several (optimization budget, router expressiveness, R1.E3 soft-train/argmax-eval mismatch, 2-hop vs 1-hop compute confound). No experiment isolates it.
5. **X001 E5 (d=16, 3 seeds, aggregate `e5_summary.json`):** L32 accuracy FP32 100%, INT8 6.64%, INT4 2.99%, discrete 100%. Packet totals incl. 9-byte header: FP32 **73 B**, INT8 **29 B**, INT4 **21 B**, discrete **10 B**. Discrete L128 = 100% in the saved aggregate **using in-process codebook correction** (`quantize_dequantize` argmax over the live codebook; `systems.py:_channel` snap path). Header-only (9 B) is **invalid** as an efficiency demo: payload tensor still carries state (`packets.py:quantize_dequantize` returns x unchanged for `fp32`/`header_only`).
6. **X001 replacement is not genuine same-convention replacement.** `runner.py:150-187` copies module **and** input/output codecs + `repr_id` from a differently-seeded (or differently-trained) system. `wrong_perm` trains on the **same deterministic `perm32`** task (`make_task('perm32')`, seed 888) — it is not a different permutation. Aggregates report only L1; raw records collapse at L≥4 for wrong_perm/incompatible. Original H5 (same-convention, ≤2 pp at L8 / ≤5 pp at L32, zero retrained params in remaining modules) is **not tested** by this code.
7. **X001 E3 saved grid is linear-only** (16 keys, all `"kind":"linear"`; `e3_summary.json`). The RESULTS.md MLP row has no aggregate evidence. Supported: private_frame + linear, 16 anchors → L8/L1 = 1.00; private_random + linear, 16 anchors → L8 = 0.032, L1 = 0.285.
8. **X001 E6 is a shared-system experiment**, not private_frame at 50% coverage. `runner.py:224` builds `NeuralSystem(task,'shared',…)`; saved keys are `perm32_d16_ls*_covNone` with `coverage=null`. The "50% coverage" text in RESULTS.md is wrong.
9. **R1.E4 is infrastructure only**: corrected models/tasks/runner + 36 passing tests, **0 training runs**. It contains no executable training pipeline (`src/` = models/tasks/runner/resources/shortcuts/reference; `run_one` requires a caller-supplied `work_fn`). Stage C–F have not started.
10. **Hypothesis numbering in RESULTS.md files is relabeled vs the frozen HYPOTHESES.md.** `HYPOTHESIS-REGISTRY.md` preserves originals. In R1.E3 RESULTS §12, "H2 falsified (learned vs fixed MIXED)" actually tests original **H3**; "H4 falsified" tests original H4 (coincidentally aligned); "H6 falsified (no fault tolerance)" overstates original H6 (graceful degradation of dropout-trained vs plain under removal — partially supported at 25% masks, falsified only for *complete* unavailability, which original H6 never promised to survive). X001 RESULTS H1–H7 are similarly permuted vs X001 HYPOTHESES.md.

## Historical record (1,119 documented runs/records, not unique training runs)

| Stage | Runs/records | Raw evidence in GitHub? |
|---|---|---|
| R1.E0 (`experiments/R1.E0.v1.md`, 100 steps) | 25 | No per-run JSON; doc table + seed fractions only. All cores ≈ chance (8.6–9.8% vs 9.09% chance): negative pilot. |
| R1.E1 (`experiments/R1.E1.md`, 300 steps) | 90 | No per-run JSON committed; doc aggregates + seed values. Recall/state ≈100% for all; parity: learned 70.27% (bimodal) < near-matched tied 84.96%. |
| R1.E2 (`experiments/R1.E2.md`, 400 steps) | 70 | **Missing.** Doc states raw JSON SHA-256 but "Full raw files are not yet stored in GitHub." Do not reconstruct. Key result: near-matched encoder-only beats all routing on parity (L32 100%). |
| R1.E3 exploratory (800 steps) | 400 `run_*.json` | Yes, `experiments/r1e3/results/` @ `66f3976`. |
| R1.E3 follow-up (1,200 steps) | 300 `conf_*.json` + 9 ablate + 6 diag (717 JSON total incl. 2 aggregates) | Yes. `peak_rss_kb=0` (Windows measurement unavailable, not zero memory). |
| AETHER-X001 E1–E6, E8 | 234 raw records (E1=1, E2=30, E3=80, E4=60, E5=15, E6=30, E8=18); E7 not executed | Yes on `research/aether-x-001` @ `4c31a7a`. Evaluation records, not all training runs. |
| R1.E4 | 0 training runs; 36 validation tests | Tests only. |

Per-file registry with SHA-256: `EXPERIMENT-REGISTRY.json` (949 records: 715 R1.E3 + 234 X001).

## What survives, bounded

- Encoder removal is a valid attribution device: with it, weight-sharing (`tied`, 3.7k params) and parameter-matched GRU solve parity where 14.7k-param learned routing often does not (at 1,200 steps). This is evidence about *these tasks/budgets*, not a proof that routing cannot work.
- Learned routing's compose advantage (+0.277 ± 0.008 vs matched GRU, 10/10 seeds) is reproducible within R1.E3's defective implementation — but R1.E3 routing had a train/inference mismatch and hop-confound, and `compose` in R1.E3 is itself confounded (target = length-offset + zero-count mod 6, `r1e3/data.py`). Treat as a lead, not a result.
- X001: independently trained private modules compose at chance (≤15% at L4, original H2) while a shared frozen codebook composes to L32 with snap correction. The codebook is extra semantic supervision (original H3 confound, correctly flagged in HYPOTHESES.md). Linear frame alignment with 16 anchors works (d=16, perm32, snap-on eval); nothing is established about MLP adapters, random-codebook alignment at length, or byte-only transfer.
- Discrete (index) payloads with receiver-side codebook snap are perfectly stable to L128 in-process. Whether this survives genuine serialize→deserialize transfer (no such runtime exists) is untested.

## Engineering blockers (detail: REPRODUCIBILITY-AUDIT.md)

Blockers for any new scientific run today: (1) no R1.E4 training loop; (2) deterministic-routing token bug in R1.E4 (`models.py:150` passes `token[:,0]` — first token for every step — while `_route` at `:111` expects per-example token IDs; `token*(h+1)` on float embeddings mod m is also ill-typed); (3) checkpoint/resume saves only global torch RNG, not the independent data `torch.Generator` (tasks use caller-supplied generators, `tasks.py:64-69`) — resumed runs will repeat/skip data unless fixed; (4) R1.E4 Stage-B gate text vs `HANDOFF.md` shortcut table disagree on which tasks are rejected (`perm_s3`, `carry_chain` rejected as order-sensitive probes); (5) X001 has no byte-only deserialization path — `serialize()` is accounting only, evaluation passes tensors; (6) packet header `op_id/step/budget` are 1-byte masked fields (`packets.py` HEADER_FMT `<BBHHBBB`) that wrap past 255; (7) no independent clean-machine reproduction of any track.

Non-blocking: R1.E4 runner otherwise sound (canonical config hash, atomic writes, schema/duplicate checks) — subject to the RNG fix.

## Next experiments (ranked, not executed — see NEXT-EXPERIMENTS.md)

A. Build R1.E4 executable training + validation pipeline; fix deterministic route + data-RNG checkpointing; freeze Stage C config. **Blocks everything.**
B. Small paired screening (seeds 0,1,2; width 16; 400 steps) in corrected R1.E4: learned soft-soft vs corrected fixed vs deterministic-token-fixed vs random vs tied1/tied2 vs param-matched GRU on `perm_s3`, `registers2`, `routing` (drop `carry_chain` or fix its shortcut first). Pre-register 5 pp minimum effect, ±5% param / ±10% MAC tolerances.
C. X002: genuine bytes-only channel (serialize → deserialize in a fresh object, no shared tensor/codebook object) + exhaustive transition validation for all 32 states × ops. Only then re-test discrete-vs-continuous at L64/L128.
D. Correct module replacement: frozen shared codebook, replacement module trained independently under the *same* codebook, codecs **not** copied; measure L1–L128 deltas vs original H5 thresholds; wrong-permutation control must use a genuinely different permutation with matched training.
E. Discrete vs continuous long-chain stability under C's byte-only channel (INT8/INT4/discrete/FP32, no snap unless snap is part of the declared receiver protocol and costed).
F. Generalization beyond finite-state memorization: held-out widths/graphs/programs (R1.E4 reference solvers + held-out split discipline), only after A–C pass.

Required evidence (must-have before any superiority claim): frozen protocol + fresh paired seeds, per-seed reporting with paired CIs/effect sizes, matched params **and** inference MACs, failure/convergence counts, clean-machine reproduction. Optional: SCRB-ACT tuning, RIM-inspired variants, E7 coordination, 6,000-step replication.

## Repository integration

`research/consolidation-001` @ `c107110` was stacked on `research/deepseek-aether-001` (`de419e8`), so `main...HEAD` shows 768 files — mostly inherited R1.E3/R1.E4 work, **not** consolidation edits. Do not merge it into `main` as-is. Recommended (see `REPOSITORY-INTEGRATION-PLAN.md`): (i) stacked PR consolidation-001 → deepseek-aether-001 for review, preserving both experimental branches and PRs #1/#2 untouched; or (ii) cherry-pick only `research/consolidation/` onto a fresh docs branch from `main` (`53e16eb`). No merge or PR closure was performed in this pass.

## Verify

```powershell
git -C aether-repo status --short --branch
py -m unittest discover -s experiments/r1e4/tests -v   # 36 tests, validation only
```

Remote verified via `git ls-remote origin`: main `53e16eb`, deepseek `de419e8`, x001 `4c31a7a`, consolidation `c107110` (+ this pass's commit). PRs #1/#2 remain open, untouched.
