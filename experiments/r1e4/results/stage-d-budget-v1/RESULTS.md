# Stage D — Capacity, Computation and Budget Sensitivity (stage-d-budget-v1)

**Protocol:** `research/deepseek-gate-a/stage-d-budget-v1.json` (frozen 2026-12-07 before training; commit `abbf948`)
**Base:** Stage C `511c093cc50506db4bb294067667bc6789de29a8`
**Benchmark:** registers2 only. 8 conditions × seeds 0–4, one continuous 1,600-step trajectory each,
evaluated at 400 / 800 / 1,600 steps (never restarted), lengths 8/16/32/64/128, 1,024 paired examples/length.
**Exploratory.** Seeds 0–2 were examined in Stage C. All 40 trajectories `completed`; no seed selection, no discards.
Aggregates computed by `aggregate_stage_d.py` (same folder): `aggregate.json`, `aggregate.csv`, `figures/`.

## Conditions

| condition | architecture | width | params (registers2) |
|---|---|---:|---:|
| gru16 | GRU (same-width) | 16 | 2,016 |
| gru_pm | GRU parameter-matched | 33 | 7,507 (+0.2% of 7,492 target) |
| tied2_16 | Tied2 recurrence | 16 | 2,016 |
| tied2_pm | Tied2 parameter-matched | 33 | 7,507 |
| fixed | corrected cyclic fixed routing | 16 | 6,912 |
| learned_soft_soft | soft train / soft inference | 16 | 7,492 |
| learned_hard_hard | hard STE train / hard inference | 16 | 7,492 |
| uniform_dense | uniform dense mixture, no router | 16 | 6,912 |

Parameter-matched ≠ computation-matched (see Resources). The learned_soft_soft checkpoint was additionally
evaluated under hard top-1 inference at every budget (`hard_inf`) — same trained parameters, no retraining.

## Accuracy @1,600 steps, mean (sd) over 5 seeds

| condition | L8 | L16 | L32 | L64 | L128 |
|---|---|---|---|---|---|
| gru16 | 0.751 (0.032) | 0.388 (0.022) | 0.321 (0.023) | 0.336 (0.029) | 0.338 (0.020) |
| gru_pm | 0.929 (0.019) | 0.565 (0.042) | 0.398 (0.023) | 0.394 (0.023) | 0.408 (0.026) |
| tied2_16 | 0.705 (0.020) | 0.356 (0.023) | 0.290 (0.012) | 0.322 (0.010) | 0.313 (0.007) |
| tied2_pm | 0.919 (0.027) | 0.623 (0.066) | 0.437 (0.034) | 0.428 (0.038) | 0.429 (0.028) |
| fixed | 0.844 (0.025) | 0.506 (0.042) | 0.373 (0.033) | 0.379 (0.025) | 0.377 (0.023) |
| learned_soft_soft | 0.914 (0.015) | 0.604 (0.058) | 0.451 (0.045) | 0.429 (0.023) | 0.430 (0.018) |
| learned_hard_hard | 0.852 (0.020) | 0.512 (0.022) | 0.378 (0.019) | 0.387 (0.021) | 0.386 (0.019) |
| uniform_dense | 0.853 (0.021) | 0.539 (0.032) | 0.405 (0.021) | 0.395 (0.016) | 0.397 (0.024) |

Baselines (1,024 paired examples/seed): majority 0.125–0.154 (L8→L128); best shortcut (last-token) 0.227/0.170/0.175/0.186/0.178.
All conditions >> baselines at every length. Length generalization remains poor everywhere (L128 ≈ 0.29–0.43 vs L8 ≈ 0.71–0.93).

## Paired differences (pp): learned_soft_soft (soft inference) minus control, mean (sd) over 5 seeds

| budget | vs gru_pm | vs tied2_pm | vs fixed | vs uniform_dense |
|---|---|---|---|---|
| 400, L8 | −14.7 (4.0) | −11.6 (3.6) | +13.3 (3.1) | +17.2 (8.2) |
| 400, L16 | −6.5 (3.5) | −4.9 (2.3) | +2.7 (1.6) | +5.5 (2.4) |
| 400, L32 | +1.3 (2.3) | +0.7 (0.8) | +2.2 (1.5) | +4.9 (1.3) |
| 400, L64 | +2.9 (1.3) | +1.8 (0.9) | +2.7 (1.1) | +5.6 (1.0) |
| 400, L128 | +2.9 (2.3) | +1.7 (1.6) | +2.2 (1.4) | +5.2 (0.8) |
| 800, L8 | −8.7 (2.5) | −7.5 (1.6) | +6.6 (1.7) | +9.1 (3.3) |
| 800, L16 | −3.8 (1.6) | −7.5 (2.8) | +4.7 (2.0) | +6.7 (2.7) |
| 800, L32 | +3.1 (3.1) | −3.6 (3.7) | +2.2 (2.6) | +2.6 (2.0) |
| 800, L64 | +2.3 (1.7) | +3.4 (2.3) | +2.1 (1.7) | +3.3 (1.2) |
| 800, L128 | +1.3 (0.4) | −2.5 (2.7) | +2.5 (2.0) | +3.0 (2.2) |
| **1600, L8** | **−1.5 (2.3)** | **−0.5 (3.9)** | **+7.0 (2.7)** | **+6.1 (2.6)** |
| **1600, L16** | +3.9 (6.5) | −1.9 (11.2) | +9.8 (7.2) | +6.5 (6.1) |
| **1600, L32** | +5.2 (4.9) | +1.4 (7.3) | +7.8 (6.0) | +4.6 (4.4) |
| **1600, L64** | +3.6 (3.8) | +0.1 (5.9) | +5.0 (4.2) | +3.4 (3.7) |
| **1600, L128** | +2.2 (4.2) | +0.1 (4.1) | +5.3 (3.5) | +3.3 (3.8) |

\* Full per-seed paired values for every budget/length/variant are in `aggregate.json` /
`aggregate.csv` (incl. `hard_inference_accuracy_from_same_checkpoint`).

### Secondary comparisons @1,600 (soft inference, pp)

- Hard top-1 inference on the soft-trained checkpoint: vs gru_pm −4.7/+0.8/+2.9/+1.6/+0.4 (L8→L128);
  vs tied2_pm −3.7/−5.0/−0.9/−1.9/−1.7; vs fixed +3.9/+6.7/+5.4/+3.0/+3.4; vs uniform_dense +3.0/+3.3/+2.2/+1.4/+1.5.
  Hard inference costs accuracy everywhere (L8: 0.914→≈0.88 region; never the best variant).
- learned_hard_hard (own training): vs gru_pm negative at every length (−7.7…−0.6);
  vs tied2_pm −11.1…−4.1; vs fixed ≈ +0.5…+0.9 (no advantage); vs uniform_dense ≈ −2.8…0.0.
  Hard–hard training learns the task (L8 0.852) but learned routing in hard mode adds nothing over fixed/uniform combining.

## Budget trajectory (accuracy vs steps)

- All conditions improve monotonically-ish 400→800→1,600 at L8 (e.g. learned_soft_soft 0.516→0.739→0.914;
  gru_pm and tied2_pm reach ≈0.92–0.93 at L8 by 1,600). At L128 all remain ≤0.43: longer training
  bought short-sequence fit, not length generalization.
- The Stage C L8 learned-routing lead does **not** survive parameter matching at longer budgets:
  at 400 steps learned_soft_soft vs gru_pm/tied2_pm is −14.7/−11.6 pp at L8 (parameter-matched
  controls learn much faster at short length); by 1,600 the gap closes to −1.5/−0.5 pp (parity, not advantage).
- Against fixed and uniform_dense the learned-routing advantage persists at 1,600 (L8 +7.0/+6.1 pp;
  L16 +9.8/+6.5 pp) but shrinks with length and budget (400-step L8 vs uniform +17.2 pp → 1,600-step +6.1 pp;
  L32→L128 margins vs uniform ≈ +3–5 pp, at/below the 5 pp meaningful threshold).

## Resources (seed-mean; analytical MACs are one batch-32 L8 forward; training MACs are forward-only dense counts, ×3 heuristic for fwd+bwd in records)

| condition | params | train time (1,600 steps) | train fwd MACs | infer MACs | latency ms/batch | train expert evals |
|---|---:|---:|---:|---:|---:|---:|
| gru16 | 2,016 | 13.6 s | 4.01e5 | 4.01e5 | 0.51 | 3.07e5 |
| gru_pm | 7,507 | 10.8 s | 1.69e6 | 1.69e6 | 0.62 | 3.07e5 |
| tied2_16 | 2,016 | 14.2 s | 7.95e5 | 7.95e5 | 1.37 | 6.14e5 |
| tied2_pm | 7,507 | 17.4 s | 3.36e6 | 3.36e6 | 2.17 | 6.14e5 |
| fixed | 6,912 | 40.2 s | 7.95e5 | 7.95e5 | 13.38 | 6.14e5 |
| learned_soft_soft | 7,492 | 90.3 s | 3.45e6 | 3.45e6 | 19.46 | 2.46e6 |
| learned_hard_hard | 7,492 | 78.2 s | 3.45e6 | 3.45e6 | 19.43 | 2.46e6 |
| uniform_dense | 6,912 | 73.1 s | 3.15e6 | 3.15e6 | 18.28 | 2.46e6 |

Notes:
- Parameter-matched controls are **not** computation-matched: gru_pm/tied2_pm use ≈1.7e6/3.4e6 MACs vs
  learned_soft_soft 3.45e6 per training forward; inference differs more (gru_pm 1.69e6, tied2_pm 3.36e6).
- learned_hard_hard inference MACs are 1.09e6 (sparse top-1 path) yet measured latency (19.4 ms) equals
  dense soft (19.5 ms): the sparse saving is analytical only in this implementation, as in Stage C.
- Fixed routing matches PRRT parameter count minus router (6,912) at 1/4 the training expert evaluations
  of dense variants and ~2.2× faster wall-clock training than learned_soft_soft, at lower accuracy.
- Routing distributions: per-module gate mass is not persisted in evaluation records (only total expert
  invocations, sparsity flags, per-class accuracies). Per-class means track accuracy closely at 1,600
  (e.g. learned_soft_soft L8 0.886 vs 0.914; L128 0.404 vs 0.430; hard_hard similar) — no class-collapse
  artifact, but module-level routing histograms remain unrecorded (known gap).

## Scientific interpretation (stage-d-budget-v1 decision criteria)

- **Beats parameter-matched GRU?** No meaningful advantage at 1,600 steps. L8 −1.5 pp; L32 +5.2 pp is the
  single cell ≥5 pp but with sd 4.9 pp across 5 seeds and inconsistent sign across lengths/budgets
  (−14.7 pp at 400 steps L8). Does not meet "maintains a meaningful advantage" robustness.
- **Beats parameter-matched Tied2?** No. Differences ≈0 pp at 1,600 (L8 −0.5, L128 +0.1; L16 −1.9 with sd 11.2 pp).
- **Beats fixed routing?** Yes, consistently (+5.0…+9.8 pp at 1,600 across lengths) — learned weighting
  beats cyclic fixed assignment.
- **Beats uniform dense mixture?** Marginally at short lengths (+6.1 pp L8, +6.5 pp L16 at 1,600),
  below 5 pp at L32–L128 (+4.6/+3.4/+3.3). Learned weighting adds a small short-sequence benefit over
  equal weighting; most of the multi-module benefit is module combining itself (~0.85 L8 for uniform vs 0.75 gru16 baseline at same width-16 scale).
- **Advantage beyond training lengths?** No. All architectures plateau ≈0.29–0.43 at L32–L128;
  learned-routing margins shrink with length vs every control.
- **Accuracy–resource trade-off?** Unfavorable. learned_soft_soft costs ~8× the training wall-clock of
  gru_pm and ~31× its inference latency for parity accuracy; ~5× tied2_pm latency for parity.
  Hard inference saves analytical MACs (3.2×) at an accuracy cost and zero measured wall-clock saving here.

### Recommendation

Per the frozen decision rule ("if no meaningful advantage survives at 1,600 steps, recommend deprioritizing
the current PRRT architecture rather than automatically escalating budgets"):

- **learned_soft_soft (dense soft routing): DEPRIORITIZE as currently implemented.** Parity with
  parameter-matched GRU/Tied2 at 4× steps; only residual edges are vs fixed/uniform combining at short lengths.
- **learned_hard_hard: DEPRIORITIZE.** No advantage over fixed (+0.5…+0.9 pp) or uniform combining;
  below parameter-matched controls at every length.
- **fixed / uniform_dense: RETAIN as controls only** (cheap, interpretable baselines for future architecture tests).
- **gru_pm / tied2_pm: RETAIN as the reference baselines** any future routed architecture must beat by ≥5 pp
  under matched parameters *and* reported computation.
- **Do NOT escalate to larger budgets for the current PRRT design.** This does not falsify packet-routed
  architectures generally — only this implementation (token-state router, dense training, width-16 modules)
  under this benchmark/budget regime. A redesign would need a fresh frozen protocol and a mechanism that
  plausibly improves length generalization, which no condition here exhibits.
- Stage E (confirmatory) is **not** launched. Historical evidence archive (`AETHER-experimental-evidence.zip`)
  was not supplied; integration remains pending.