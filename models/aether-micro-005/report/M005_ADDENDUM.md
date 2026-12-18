# AETHER-M005 — Addendum to M005_REPORT.md (integrity corrections)

This addendum corrects `report/M005_REPORT.md` findings verified against frozen source artifacts (`config.json`, `results/selection.json`, `results/evals/{selection,test}/*`, `results/compute/benchmark.json`, run `progress.json`/`summary.json`). No source artifact was modified; only this new addendum file is added (M005 historical evidence preserved untouched).

## 1. Condition labels corrected (report §23–28, §67)

`config.json` `factorial.conditions` (frozen before training) defines:

| condition | diversity | eoa | procedural_family | meaning |
|---|---|---|---|---|
| A | original | false | m003_frozen_train | M004 condition B recipe continued verbatim (no EOA) |
| B | diversified | false | diversified_no_eoa | diversified mix, no EOA |
| C | original | true | m003_frozen_train+eoa | M003 frozen windows with EOA after every answer |
| D | diversified | true | diversified+eoa | Diversified mix, every answer ends with EOA |

Report errors corrected:
- **A is NOT "natural-language continuation / expanded natural text only."** A is the M004 condition-B mixed retrieval recipe continued (procedural, no EOA). M005 has **no** natural-only condition (M004's condition A was natural-only; M005 continues only from M004 condition-B parent checkpoints).
- **B is NOT "M003's exact retrieval recipe."** B is the diversified procedural family without EOA.
- **C/D are NOT simply "improved curriculum."** C/D are EOA (termination-delimiter) conditions on the original and diversified families respectively.
- The report's line 67 phrase "condition A (natural-only) won the selection ladder" is wrong on both counts (A is not natural-only; winner table already says condition A).

## 2. Validation vs test BPB kept separate (report §53)

Selection evidence JSONs carry distinct fields:
- `validation_bpb` (seed_floor 7,000,000) — used for selection only; winner cont_A_seed1 milestone_4997120: val BPB 2.400235180868057 (14602 windows).
- `test_bpb` (seed_floor 6,000,000) — final held-out protocol; same checkpoint: test BPB 2.428860579904606 (26547 windows).
- Parents also carry distinct fields: seed0 test BPB ~2.413 (test JSON) vs seed1 test BPB ~2.326 (test JSON).

The report compared winner *validation* BPB (2.4002) against parent *test* BPB (~2.326) — a metric-mix that understates the regression. Correct like-for-like comparisons:
- vs parent test BPB: seed0 2.413, seed1 2.326 → winner test BPB 2.429 (worse than both).
- vs parent val BPB (selection evidence): need the selection-mode parent JSON val_bits_per_byte (checkpoint_metadata). Same order of magnitude.

Conclusion: natural-language held-out quality did not clearly improve (small regression on the winner; C/D finals reach 2.314–2.327 test BPB, comparable to parents).

## 3. Success criteria table reconciled to frozen targets (report §49–59 vs config.json `targets`)

Frozen targets (`config.json` `targets`, status FROZEN TARGETS):

| criterion | frozen target | winner / best result | met? |
|---|---|---|---|
| test_bpb_max | 2.4 | winner A1 test BPB 2.429 | ✗ (no cell ≤2.4; C/D finals 2.314–2.327 qualify on test) |
| test_familiar_fixed_exact_min (in_dist) | 0.8 | A1 0.793, C1 0.797; C/D ~0.77–0.80 | borderline ✗ (just under 0.8) |
| test_unseen_formatting_min | 0.5 | all cells ≤0.043 | ✗ |
| test_unseen_combinations_min | 0.4 | all cells ≤0.039 | ✗ |
| test_combined_ood_min | 0.2 | all cells ≤0.027 | ✗ |
| test_free_termination_min (C/D EOA cells) | 0.95 | C/D ~0.90–0.94 | ✗ just under |
| test_free_terminated_and_exact_min | 0.7 | C/D te+exact ~0.69–0.76 | borderline (C0 0.762 meets; others just under) |

Report row statuses ("mixed/no clear win", "✓ met", "✗ not meaningfully solved", etc.) are directionally right for the narrative but should be read against these frozen numeric targets; some cells the report marked borderline ("~met") are strict failures vs the frozen targets, and the report's in-dist criterion (0.8) is met only marginally by C1 (0.797).

## 4. Ranking ladder and chronology (frozen)

Selection basis: validation evidence only (selection seed floor 7,000,000); n_candidates 26 (8 trajectories × 3 milestones + 2 parents). Ladder (desc unless noted):
1. in_distribution fixed_exact_rate (desc)
2. unseen_formatting + combinations fixed_exact_rate sum (desc)
3. combined_ood fixed_exact_rate (desc)
4. counterfactual both_fixed_exact_rate (desc)
5. EOA cells (C/D) in_distribution free_terminated_and_exact_rate (desc, else 0)
6. validation BPB (asc)
7. continued_bytes (asc)

Winner: cont_A_seed1__milestone_4997120.weights.json — condition A, parent_seed 1, continued_bytes 4997120, val BPB 2.4002, ind fixed 0.8789, weights_sha256 e6b13e7e81d1967d90fdaecf28be900fd9c8f3a54e5e420aebaa9e44cc945bf8. Ladder tuple [-0.87890625, -0.05859375, -0.03515625, -0.64453125, 0, 2.400235180868057, 4997120].

Chronology: 24 cont candidates (cont_X_seedY milestones 999424 < 2498560 < 4997120) + parent entries (cont_B_seed*/milestone_19996672). Logs: `a0/b0/c0/d0_final_sel.log`, `b1/c1/d1_final_sel.log`, `c1_final_sel_fg3.log`.

## 5. Hash verification (all match)

- All 24 `results/runs/*/milestone_*.weights.pt` vs recorded `weights_sha256` in selection JSONs: 24/24 match.
- Parents vs config.json `parents.*.weights_sha256`: seed0 998e9d5d…0295 MATCH; seed1 52aaabb8…ddc0 MATCH.
- Winner file sha E6B13E7E…945BF8 matches selection.json recorded value exactly.
- Probe/smoke .pt files (bench_probe, smoke_capcheck, smoke_probe) are unrecorded (no selection JSON) — expected; probe/smoke runs only.

## 6. Compute accounting (within budget)

- wall_clock_cap_seconds = 6246.649237866301 s (cumulative across all 8 trajectories incl. eval/checkpoint overhead); frozen by `scripts/benchmark_m005.py` before substantive training; cross-check: projected 4164.4328252442 s × 1.5 = cap exactly.
- Per-run wall: A0 319.76, A1 382.95, B0 340.85, B1 347.00, C0 317.30, C1 316.93, D0 330.34, D1 314.14 s. Sum = 2669.2790709 s; incl. probes (bench 17.45, smoke_capcheck 14.40, smoke_probe 15.26) = 2716.3886001 s. Within budget; headroom 3530.26 s.
- Actual bytes: 8 × 4,997,120 = 39,977,280 vs budget 40,000,000 (total_additional_processed_bytes), strict R0 ok.

## 7. Bottom line (unchanged)

Natural-language held-out quality did not clearly improve (small regression on the winner; no natural-only condition exists in M005). Retrieval retained/improved (in-dist fixed ~0.73–0.80). Counterfactual both-answer improved (0.38–0.65 vs parents 0.37–0.43). Unseen formatting not solved (≤0.043). EOA termination learned (~0.90–0.94 te) but terminated-and-exact only ~0.69–0.76. Scaling beyond 333K params / 128-byte context is justified before claiming dependable contextual QA. Do not claim general QA capability from procedural tests (M004 S9).

## Deliverables location

Private owner package: `models/aether-micro-005/package-out/`. Evidence: `models/aether-micro-005/results/`, `config.json`, `data/manifest.json`. Weights NOT published; private unless owner approves.
