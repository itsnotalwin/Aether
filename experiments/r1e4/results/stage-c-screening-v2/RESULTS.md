# Stage C Screening (stage-c-screening-v2) — Results

> **Exploratory screening only.** 3 seeds (0, 1, 2). Do not cite as confirmatory.
> Source commit: `a1a742df211e06a15b79c0e8bea89ce063ba3f3c` (pushed before training).
> Protocol: `research/deepseek-gate-a/stage-c-screening-v2.json` (v1 preserved).
> Raw records: `experiments/r1e4/results/stage-c-screening-v2/raw/` (72 files, all `completed`).
> Historical evidence integration (`AETHER-experimental-evidence.zip`): **pending** — archive not supplied.

## 1. Setup and integrity

- Grid: 8 architectures × 3 tasks × 3 seeds = **72 runs**; width 16, modules 4, routed hops 2,
  400 steps, batch 32, AdamW lr 0.003, training lengths 4–8 cyclic, CPU-only, 1 torch thread.
- Every trained model evaluated (no per-length retraining) at lengths 8/16/32/64/128 on
  1,024 paired examples per length; paired data seed `seed+90000+length*1000` (identical across
  architectures), independent eval routing seeds.
- Majority/shortcut baselines recorded per condition on the same paired eval data
  (kind: fit on train-length-8 data, scored on the paired eval sets).
- Stochastic-routing reproducibility corrected and tested: dedicated routing Generator
  (`seed+20000`), eval routing isolated/restored, checkpoints persist routing RNG state,
  bitwise-resume test extended to random routing. Non-finite losses fail a run (none occurred).
  Full regression suite: **45 tests pass**.
- Run time ≈ 19.9 min total (GRU ~5 s/run; PRRT variants ~13–34 s/run). Per-run records and
  checkpoints (every 50 steps) persisted throughout, so the grid was resumable.

## 2. Accuracy (mean ± sd over 3 seeds)

| task / arch | L8 | L16 | L32 | L64 | L128 | params |
|---|---|---|---|---|---|---|
| registers2/gru | 0.445±0.043 | 0.253±0.013 | 0.257±0.013 | 0.266±0.007 | 0.290±0.012 | 2016 |
| registers2/tied1 | 0.445±0.043 | 0.253±0.013 | 0.257±0.013 | 0.266±0.007 | 0.290±0.012 | 2016 |
| registers2/tied2 | 0.347±0.023 | 0.221±0.010 | 0.221±0.021 | 0.232±0.004 | 0.243±0.003 | 2016 |
| registers2/fixed | 0.388±0.011 | 0.238±0.006 | 0.254±0.027 | 0.266±0.007 | 0.268±0.016 | 6912 |
| registers2/random | 0.248±0.029 | 0.204±0.013 | 0.205±0.019 | 0.217±0.011 | 0.219±0.011 | 6912 |
| registers2/learned_soft_soft | 0.512±0.026 | 0.261±0.003 | 0.276±0.007 | 0.285±0.008 | 0.292±0.018 | 7492 |
| registers2/learned_hard_hard | 0.430±0.034 | 0.244±0.003 | 0.265±0.017 | 0.272±0.010 | 0.282±0.023 | 7492 |
| registers2/learned_soft_hard | 0.501±0.029 | 0.268±0.002 | 0.267±0.008 | 0.289±0.005 | 0.289±0.018 | 7492 |
| routing/gru | 0.069±0.012 | 0.063±0.002 | 0.058±0.010 | 0.068±0.004 | 0.056±0.003 | 2256 |
| routing/tied1 | 0.069±0.012 | 0.063±0.002 | 0.058±0.010 | 0.068±0.004 | 0.056±0.003 | 2256 |
| routing/tied2 | 0.066±0.008 | 0.069±0.005 | 0.062±0.005 | 0.066±0.004 | 0.054±0.003 | 2256 |
| routing/fixed | 0.058±0.008 | 0.064±0.007 | 0.066±0.005 | 0.057±0.002 | 0.052±0.002 | 7152 |
| routing/random | 0.065±0.011 | 0.060±0.012 | 0.065±0.003 | 0.058±0.006 | 0.063±0.013 | 7152 |
| routing/learned_soft_soft | 0.059±0.014 | 0.068±0.013 | 0.056±0.003 | 0.063±0.009 | 0.061±0.001 | 7732 |
| routing/learned_hard_hard | 0.065±0.013 | 0.065±0.010 | 0.061±0.008 | 0.063±0.009 | 0.062±0.004 | 7732 |
| routing/learned_soft_hard | 0.062±0.003 | 0.071±0.003 | 0.063±0.009 | 0.065±0.005 | 0.060±0.001 | 7732 |
| perm_s3/gru | 0.316±0.017 | 0.332±0.012 | 0.344±0.009 | 0.313±0.009 | 0.328±0.012 | 1779 |
| perm_s3/tied1 | 0.316±0.017 | 0.332±0.012 | 0.344±0.009 | 0.313±0.009 | 0.328±0.012 | 1779 |
| perm_s3/tied2 | 0.319±0.021 | 0.320±0.016 | 0.351±0.004 | 0.314±0.008 | 0.330±0.020 | 1779 |
| perm_s3/fixed | 0.318±0.029 | 0.334±0.009 | 0.331±0.011 | 0.326±0.002 | 0.329±0.011 | 6675 |
| perm_s3/random | 0.314±0.012 | 0.325±0.009 | 0.323±0.007 | 0.323±0.005 | 0.338±0.018 | 6675 |
| perm_s3/learned_soft_soft | 0.321±0.022 | 0.326±0.009 | 0.346±0.001 | 0.333±0.011 | 0.326±0.014 | 7255 |
| perm_s3/learned_hard_hard | 0.311±0.016 | 0.331±0.017 | 0.342±0.007 | 0.330±0.021 | 0.331±0.021 | 7255 |
| perm_s3/learned_soft_hard | 0.328±0.015 | 0.324±0.014 | 0.337±0.014 | 0.340±0.015 | 0.331±0.017 | 7255 |

Shortcuts (best of majority/first/last/bag-NB, seed 0; identical across architectures):
registers2 0.227/0.170/0.175/0.186/0.178 (L8→L128); routing 0.065/0.062/0.082/0.078/0.062;
perm_s3 0.367/0.357/0.346/0.351/0.322.

Figures: [accuracy_vs_length.png](figures/accuracy_vs_length.png),
[learning_curves.png](figures/learning_curves.png) (same folder).

## 3. Paired differences (learned − control, mean over 3 seeds)

**registers2** (the only differentiating task):

| learned | control | L8 | L16 | L32 | L64 | L128 |
|---|---|---|---|---|---|---|
| soft_soft | gru | +0.067 | +0.008 | +0.019 | +0.019 | +0.002 |
| soft_soft | tied2 | +0.165 | +0.040 | +0.055 | +0.052 | +0.049 |
| soft_soft | fixed | +0.124 | +0.023 | +0.021 | +0.019 | +0.024 |
| soft_soft | random | +0.264 | +0.058 | +0.071 | +0.067 | +0.073 |
| hard_hard | gru | −0.015 | −0.009 | +0.008 | +0.007 | −0.008 |
| hard_hard | tied2 | +0.083 | +0.023 | +0.044 | +0.040 | +0.039 |
| hard_hard | fixed | +0.042 | +0.007 | +0.010 | +0.007 | +0.014 |
| hard_hard | random | +0.182 | +0.041 | +0.060 | +0.055 | +0.063 |
| soft_hard | gru | +0.056 | +0.015 | +0.010 | +0.023 | −0.001 |
| soft_hard | tied2 | +0.154 | +0.047 | +0.046 | +0.056 | +0.047 |
| soft_hard | fixed | +0.113 | +0.030 | +0.013 | +0.023 | +0.021 |
| soft_hard | random | +0.253 | +0.064 | +0.062 | +0.072 | +0.070 |

**routing**: all paired differences within ±0.011 at every length — no architecture learns it.
**perm_s3**: all paired differences within ±0.027 — no architecture separates; every model sits
at/below the best-shortcut baseline (0.32–0.37).

Observations:
- `gru` and `tied1` are numerically identical in mean/sd on all three tasks (tied1 with hops=1
  reduces to the same computation; small per-seed loss-trace differences only). Treat tied1 as a
  duplicate control, not an independent condition.
- registers2: learned soft routing (soft_soft, soft_hard) leads at L8 (+0.06/+0.07 over GRU),
  but the advantage collapses beyond the training length range (L16+, ≤+0.02 over GRU) and all
  architectures converge to 0.26–0.29 at L128, well above the 0.18 shortcut but far from solved.
- Loss curves: registers2 loss still decreasing at step 400 for the learned variants
  (soft_soft/soft_hard ≈ 1.47 → curve still falling); routing and perm_s3 losses are flat
  (2.76 / 1.10) — no learning signal at this budget for any architecture.

## 4. Resource accounting (seed 0; probe at L8, batch 32)

Measured invocations are split training vs inference. Analytical forward MACs are reported
separately for training-mode and inference-mode forwards; dense training MACs are never
estimated from sparse inference counts.

| task/arch | params | train invocations | inference invocations | fwd MACs (train mode) | fwd MACs (inference mode) | latency ms |
|---|---|---|---|---|---|---|
| registers2/gru | 2016 | 76,800 | 253,952 | 401,408 | 401,408 | 0.51 |
| registers2/tied1 | 2016 | 76,800 | 253,952 | 401,408 | 401,408 | 0.72 |
| registers2/tied2 | 2016 | 153,600 | 507,904 | 794,624 | 794,624 | 1.45 |
| registers2/fixed | 6912 | 153,600 | 507,904 | 794,624 | 794,624 | 15.36 |
| registers2/random | 6912 | 153,600 | 507,904 | 794,624 | 794,624 | 18.74 |
| registers2/learned_soft_soft | 7492 | 614,400 | 2,031,616 | 3,448,832 | 3,448,832 | 20.38 |
| registers2/learned_hard_hard | 7492 | 614,400 | 507,904 | 3,448,832 | 1,089,536 | 19.72 |
| registers2/learned_soft_hard | 7492 | 614,400 | 507,904 | 3,448,832 | 1,089,536 | 18.97 |
| routing/gru | 2256 | 89,600 | 259,072 | 450,560 | 450,560 | 0.55 |
| routing/tied1 | 2256 | 89,600 | 259,072 | 450,560 | 450,560 | 0.80 |
| routing/tied2 | 2256 | 179,200 | 518,144 | 892,928 | 892,928 | 1.59 |
| routing/fixed | 7152 | 179,200 | 518,144 | 892,928 | 892,928 | 15.30 |
| routing/random | 7152 | 179,200 | 518,144 | 892,928 | 892,928 | 21.33 |
| routing/learned_soft_soft | 7732 | 716,800 | 2,072,576 | 3,842,048 | 3,842,048 | 26.33 |
| routing/learned_hard_hard | 7732 | 716,800 | 518,144 | 3,842,048 | 1,187,840 | 35.26 |
| routing/learned_soft_hard | 7732 | 716,800 | 518,144 | 3,842,048 | 1,187,840 | 20.35 |
| perm_s3/gru | 1779 | 76,800 | 253,952 | 394,752 | 394,752 | 0.54 |
| perm_s3/tied1 | 1779 | 76,800 | 253,952 | 394,752 | 394,752 | 0.72* |
| perm_s3/tied2 | 1779 | 153,600 | 507,904 | 794,624→787,968 | 787,968 | 1.90 |
| perm_s3/fixed | 6675 | 153,600 | 507,904 | 787,968 | 787,968 | 11.94 |
| perm_s3/random | 6675 | 153,600 | 507,904 | 787,968 | 787,968 | 19.32 |
| perm_s3/learned_soft_soft | 7255 | 614,400 | 2,031,616 | 3,442,176 | 3,442,176 | 18.09 |
| perm_s3/learned_hard_hard | 7255 | 614,400 | 507,904 | 3,442,176 | 1,082,880 | 18.76 |
| perm_s3/learned_soft_hard | 7255 | 614,400 | 507,904 | 3,442,176 | 1,082,880 | 20.03 |

\* tied1 perm_s3 latency mean 0.76 ms (median). Training-mode forward MACs for perm_s3/tied2
are 787,968 (same as inference). Backward-inclusive training estimate = 3× forward (documented
heuristic, not measured FLOPs). Memory: ~300 MB RSS recorded per run. Per-class accuracies are
in each raw record (`metrics.eval_by_length[L].per_class_accuracy`); registers2 classes 11/15
are ~0 for all architectures at L8.

Key cost facts:
- Hard routing gives a real **analytical** inference saving (~3.2× fewer forward MACs than dense
  soft, 1.09M vs 3.45M on registers2) but **no wall-clock saving** on this CPU implementation
  (19–20 ms vs 20 ms; routing hard_hard is even slower). The saving is only realized with a
  genuinely sparse kernel.
- PRRT variants are ~30–40× slower per inference batch than the GRU and ~4.5× slower to train,
  at ~3.5× the parameters. The width-16 GRU is a same-width (not parameter-matched) baseline:
  2016 vs 7492 parameters on registers2.

## 5. Answers to the screening questions

1. **Which architectures learn each task reliably?** registers2: all architectures learn above
   shortcut level at L8; learned soft variants best. routing: none. perm_s3: none (all at/below
   best shortcut; losses flat).
2. **Does learned routing beat corrected fixed/random routing?** On registers2 at L8, yes
   clearly (+0.11…+0.26 vs fixed/random); beyond L8 the margin shrinks to +0.02…+0.07. On the
   other two tasks there is nothing to beat — nothing learns.
3. **Does learned routing beat tied2 at comparable depth?** On registers2, yes at all lengths
   (+0.04…+0.17), largest at L8. But tied2 is same-width with far fewer parameters, so this
   confounds routing with capacity — a parameter-matched control is required before any
   routing-specific claim.
4. **Does performance survive longer unseen lengths?** No architecture retains its L8 advantage;
   registers2 accuracy drops by ~half from L8 to L16+ for every architecture and plateaus.
   Length generalization is unsolved by all candidates at this budget.
5. **Does hard routing reduce inference cost usefully?** Analytically yes (~3.2× forward MACs);
   in wall-clock on this implementation, no. Do not claim a practical speedup.
6. **Consistent across seeds?** With 3 seeds, registers2 ordering (learned soft > GRU/tied1 >
   fixed > tied2 > random at L8) is consistent; routing/perm_s3 show only noise-level variation.
   Three seeds cannot confirm anything definitively.
7. **Which configs justify budget-sensitivity (Stage D)?** registers2 with learned_soft_soft and
   learned_soft_hard (loss still falling at 400 steps — test longer training), plus
   parameter-matched GRU and matched-depth tied controls. routing/perm_s3 first need a
   diagnosability check (can *any* architecture learn them with more steps / different width?)
   before budget sweeps are meaningful.
8. **Lower priority?** random routing (worst on registers2, no compensating benefit),
   tied1 (duplicate of GRU), and hard_hard as a *training* variant (no accuracy benefit over
   soft_hard; keep only as an inference-mode comparison).

## 6. Caveats

- Exploratory, n=3. No confirmatory claims. No superiority claim without parameter- and
  computation-matched controls.
- The GRU comparator is same-width only (2016 vs 7492 params on registers2).
- Optimization speed, capacity, depth, and routing effects are confounded in this grid by design
  (screening); §5 separates them only qualitatively.
- Negative results preserved: routing and perm_s3 are unsolved by every architecture here.
- Next stage (Stage D proposal) is in `HANDOFF.md`. Nothing from Stage D/E was run.
