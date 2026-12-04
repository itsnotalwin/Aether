# EXPERIMENT-PLAN — R1.E3 (deepseek-001)

Written and committed **before** confirmatory runs. Exploratory phase may adapt; confirmatory
phase is frozen by this file. Status: exploratory plan for R0/R1 budget.

## 1. Research question
When the shared recurrent encoder is removed and per-symbol computation is performed by a pool of
small neural modules, do learned packet-routed transitions provide a measurable, attributable
benefit over conventional and weight-tied recurrence — in accuracy, length generalization, or
robustness to module loss — at matched parameter and inference budgets?

## 2. Hypotheses
See `HYPOTHESES.md` (H1–H8). Primary: H1, H3, H4, H5. Secondary: H2, H6, H7, H8.

## 3. Architecture variants
- Variant A: PRRT (`learned`, plus `fixed`, `random` routing controls).
- Variant B: SCRB (`scrb`, adaptive-depth shared-weight cellular blackboard).
- Baselines: `gru`, `gru_matched`, `tied` (+ `tied_matched`), `rim`.
All encoder-free except the conventional `gru*` controls (which are the point of comparison).

## 4. Tasks (procedural, independent reference labels)
1. `parity` — binary sum with initial bit, mod 2.
2. `modadd` — sum mod 11.
3. `state` — hold/toggle/reset0/reset1 finite-state.
4. `resetfree` — hold/toggle only (stress, no reset).
5. `recall` — first/last symbol (sequence manipulation).
6. `compose` — two interleaved op streams whose effects must be composed (e.g. add stream A then
   apply stream B permutation), intermediate state maintained.
7. `multop` — running composition over a 4-op set with carry (multi-operation algorithmic).
8. `graph` — small directed-graph reachability/step (if time; evaluate unseen sizes).
All labels validated against independent Python references in `data.py` (`tests.py` asserts this).
Chance and majority-class baselines reported per task/length.

## 5. Configurations (exploratory)
- width d=24, modules M=4, hops H=2 (Variant A); K=4 cells, T_max=4 (SCRB); N=4 mechanisms (RIM).
- Train lengths 4–8 (cycle 4,5,6,7,8); eval lengths 8,16,32,64,128.
- AdamW lr 3e-3, batch 32, steps 400 (exploratory), FP32, torch.set_num_threads(1).
- Seeds: exploratory 0–4 (5 seeds). Confirmatory: 10 fresh paired seeds (e.g. 20–29), separate
  tune seeds (30–34) and final-eval seeds (500000+ range), never tuned on final eval.
- 512 eval draws per (seed, length, condition); eval RNG disjoint from train RNG.

## 6. Primary metrics
Accuracy vs length (L8/16/32/64/128), chance, majority. Secondary: total params, active params,
train seconds, inference latency, module-invocation count, route entropy, per-module ablation
delta, removal curves (0/25/50/75%). Paired seed differences with mean, sample SD, and a paired
bootstrap 95% interval (10k resamples) — no significance manufactured.

## 7. Success criteria
Per `HYPOTHESES.md` decision rule. A "success" is a bounded, matched-budget advantage on a
primary metric exceeding paired uncertainty, or a rigorous informative negative result.

## 8. Failure / stop criteria
- Stop a run group early if all variants are at chance/majority on a task after 2× steps (task too
  hard or shortcut-only) — record and move on; do not scale blindly.
- Stop expanding a variant if two independent seeds show it cannot exceed the strongest baseline.
- Abort confirmatory if exploratory variance is so large that 10 seeds cannot resolve the
  decision-rule margin (report the inconclusive result honestly).

## 9. Resource budgets (R0)
Local CPU only: Intel i5-9400F (6c), 8 GB RAM, no usable CUDA (NVIDIA G210 legacy, not used).
No paid compute, no cloud, no large downloads, no GitHub Actions training. Models ≤ ~25k params.
Target: exploratory grid completes in < ~1–2 CPU-hours; confirmatory scales only if justified.
Record actual hardware, Python 3.12, torch CPU version, wall time, peak RAM (via resource module).

## 10. Methodology
Smoke test (tiny) → label validation → tiny-batch overfit (must reach ~100% on 16 examples) →
cheap exploratory runs → expand only if justified → freeze → confirmatory with fresh paired
seeds. Preserve unsuccessful runs and raw JSON. Do not tune on final eval. Commit raw + aggregated
results with source commit hash and config id.

## 11. Deliverables
This directory: plan, architecture, hypotheses, context, `data.py`, `models.py`, `train.py`,
`run_experiments.py`, `aggregate.py`, `tests.py`, `results/` (raw + aggregated), `RESULTS.md`,
`LIMITATIONS.md`, `HANDOFF.md`, paper contribution section. Push branch, open PR, do not merge.