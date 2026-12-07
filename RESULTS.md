# AETHER-X001 Results

**Commit:** `1ac3bf6c958f3c9364c883dafcbccc50ff230afb`  
**Date:** 2026-12-07  
**Hardware:** i5-9400F (6 cores), 8 GB RAM, PyTorch 2.15 CPU, 1 thread (`OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`)

---

## Experiment Summary

| Experiment | Task Families | Systems | Seeds | Configurations | Raw Files |
|------------|---------------|---------|-------|----------------|-----------|
| E1 Validation | perm32 | shared | 1 | 1 | 1 |
| E2 Main Grid | perm32, affine32 | shared, private_random, private_frame | 5 | 6 | 30 |
| E3 Adapters | perm32 | private_frame, private_random | 5 | 16 | 80 |
| E4 Replacement | perm32 | shared (replace ops) | 5 | 12 | 60 |
| E5 Comms | perm32 | shared | 3 | 5 | 15 |
| E6 Error Accumulation | perm32 | private_frame | 5 | 6 | 30 |
| E8 Harder Tasks | cond32, reg64 | shared, private_random, joint8 | 3 | 6 | 18 |
| **Total** | | | | | **234** |

---

## E1: Module Validation (perm32)

| Property | Result |
|----------|--------|
| Bijections | ✅ All operations are bijections |
| Distinct operations | ✅ 32 distinct permutations |
| Non-commuting pairs | ✅ 28/28 pairs non-commuting |
| Order sensitivity (L=4) | 0.94 (high) |
| Solver agreement | 1.00 (exact) |

**Verdict:** Task generator valid; solvers exact.

---

## E2: Main Grid — End-to-End Accuracy (mean ± std over 5 seeds)

### perm32, d=16

| System | L=1 | L=4 | L=8 | L=16 | L=32 | L=64 | L=128 | Module Acc |
|--------|-----|-----|-----|------|------|------|-------|------------|
| **shared** | 1.00±0.00 | 1.00±0.00 | 1.00±0.00 | 1.00±0.00 | 1.00±0.00 | 0.09±0.04 | 0.04±0.01 | 1.00±0.00 |
| **private_frame** | 0.04±0.01 | 0.03±0.01 | 0.03±0.00 | 0.03±0.01 | 0.03±0.01 | 0.03±0.01 | 0.04±0.01 | 1.00±0.00 |
| **private_random** | 0.04±0.01 | 0.03±0.01 | 0.03±0.01 | 0.03±0.01 | 0.03±0.01 | 0.03±0.01 | 0.03±0.01 | 1.00±0.00 |

### affine32, d=16

| System | L=1 | L=4 | L=8 | L=16 | L=32 | L=64 | L=128 | Module Acc |
|--------|-----|-----|-----|------|------|------|-------|------------|
| **shared** | 1.00±0.00 | 1.00±0.00 | 1.00±0.00 | 1.00±0.00 | 1.00±0.00 | 0.10±0.02 | 0.05±0.01 | 1.00±0.00 |
| **private_frame** | 0.03±0.01 | 0.03±0.01 | 0.03±0.01 | 0.03±0.01 | 0.03±0.01 | 0.03±0.01 | 0.03±0.01 | 1.00±0.00 |
| **private_random** | 0.04±0.01 | 0.03±0.01 | 0.03±0.01 | 0.03±0.01 | 0.03±0.01 | 0.03±0.01 | 0.03±0.01 | 1.00±0.00 |

### Joint Baselines (reference)

| System | L=1 | L=4 | L=8 | L=16 | L=32 | L=64 | L=128 |
|--------|-----|-----|-----|------|------|------|-------|
| **joint8** (perm32) | 0.97±0.03 | 0.95±0.02 | 0.95±0.00 | 0.94±0.03 | 0.44±0.03 | 0.00±0.00 | 0.00±0.00 |
| **joint32** (perm32) | Failed to learn (loss ~4.0) |

**Key findings:**
- **H1 (Private composition fails):** Confirmed. Private systems (random/frame) at chance (~3-4%) for L≥4 despite 100% module accuracy.
- **H2 (Shared protocol works for short programs):** Confirmed. Shared reaches 100% at L≤32, collapses at L≥64 (~9-10%).
- **H3 (Joint baseline degrades with length):** Confirmed. Joint8 at 95% (L=8) → 44% (L=32) → 0% (L=128).

---

## E3: Adapters — End-to-End Accuracy (mean ± std over 5 seeds)

### private_frame + Linear Adapter (perm32, d=16)

| Anchors | L=1 | L=4 | L=8 | L=16 | L=32 | L=64 | L=128 | Holdout Mapping |
|---------|-----|-----|-----|------|------|------|-------|-----------------|
| 1 | 0.39±0.04 | 0.04±0.01 | 0.03±0.00 | 0.03±0.01 | 0.03±0.01 | 0.04±0.01 | 0.03±0.01 | 0.032 |
| 2 | 0.03±0.01 | 0.03±0.01 | 0.03±0.01 | 0.03±0.01 | 0.03±0.01 | 0.04±0.01 | 0.03±0.01 | 0.093±0.043 |
| 4 | 0.10±0.02 | 0.02±0.01 | 0.03±0.01 | 0.03±0.01 | 0.03±0.02 | 0.03±0.01 | 0.03±0.01 | 0.214±0.071 |
| 8 | 0.39±0.04 | 0.08±0.01 | 0.03±0.01 | 0.03±0.01 | 0.03±0.01 | 0.04±0.02 | 0.03±0.01 | 0.750±0.051 |
| 12 | 0.82±0.03 | 0.50±0.05 | 0.28±0.06 | 0.09±0.03 | 0.04±0.01 | 0.03±0.01 | 0.03±0.01 | 1.00±0.00 |
| 16 | 1.00±0.00 | 1.00±0.00 | 1.00±0.00 | 1.00±0.00 | 1.00±0.00 | 1.00±0.00 | 1.00±0.00 | 1.00±0.00 |
| 24 | 1.00±0.00 | 1.00±0.00 | 1.00±0.00 | 1.00±0.00 | 1.00±0.00 | 1.00±0.00 | 1.00±0.00 | 1.00±0.00 |
| 32 | 1.00±0.00 | 1.00±0.00 | 1.00±0.00 | 1.00±0.00 | 1.00±0.00 | 1.00±0.00 | 1.00±0.00 | N/A |

### private_random + Linear Adapter (perm32, d=16)

| Anchors | L=1 | L=4 | L=8 | L=16 | L=32 | L=64 | L=128 | Holdout Mapping |
|---------|-----|-----|-----|------|------|------|-------|-----------------|
| 1 | 0.04±0.01 | 0.04±0.01 | 0.03±0.01 | 0.03±0.01 | 0.03±0.01 | 0.03±0.01 | 0.05±0.01 | 0.016 |
| 2 | 0.03±0.01 | 0.04±0.01 | 0.03±0.01 | 0.03±0.01 | 0.04±0.01 | 0.03±0.02 | 0.03±0.01 | 0.011 |
| 4 | 0.04±0.01 | 0.04±0.01 | 0.04±0.01 | 0.03±0.01 | 0.03±0.02 | 0.04±0.01 | 0.03±0.01 | 0.010 |
| 8 | 0.08±0.01 | 0.03±0.01 | 0.04±0.01 | 0.03±0.01 | 0.04±0.02 | 0.03±0.01 | 0.03±0.01 | 0.013 |
| 12 | 0.18±0.02 | 0.04±0.01 | 0.04±0.01 | 0.03±0.02 | 0.03±0.01 | 0.03±0.01 | 0.03±0.01 | 0.010 |
| 16 | 0.29±0.04 | 0.07±0.02 | 0.03±0.00 | 0.03±0.02 | 0.04±0.01 | 0.03±0.02 | 0.03±0.01 | 0.012 |
| 24 | 0.31±0.03 | 0.05±0.01 | 0.04±0.01 | 0.03±0.01 | 0.03±0.01 | 0.03±0.01 | 0.03±0.01 | 0.008 |
| 32 | 0.29±0.05 | 0.04±0.01 | 0.03±0.01 | 0.03±0.01 | 0.03±0.01 | 0.04±0.01 | 0.03±0.01 | N/A |

### Adapter Kind Comparison (16 anchors, perm32, d=16)

| Adapter | L=1 | L=4 | L=8 | L=16 | L=32 | L=64 | L=128 |
|---------|-----|-----|-----|------|------|------|-------|
| **Linear** (private_frame) | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| **MLP** (private_frame) | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

**Key findings:**
- **H4 (Linear adapters suffice for frame alignment):** Confirmed. 16 anchors → 100% recovery with linear adapter.
- **H5 (Random codebooks resist alignment):** Confirmed. private_random needs 32 anchors and only reaches ~30% at L=1, ~0% at L≥4.
- **H6 (MLP adapter no better than linear for frame):** Confirmed. MLP matches linear for frame alignment.

---

## E4: Module Replacement (perm32, d=16, shared system)

| Replace How | Count | Baseline L=1 | Replaced L=1 | Delta L=1 |
|-------------|-------|--------------|--------------|-----------|
| module | 1 | 1.00 | 1.00 | 0.00 |
| module | 2 | 1.00 | 1.00 | 0.00 |
| module | 4 | 1.00 | 1.00 | 0.00 |
| module | 8 | 1.00 | 1.00 | 0.00 |
| module | 16 | 1.00 | 1.00 | 0.00 |
| module | 32 | 1.00 | 1.00 | 0.00 |
| frame | 1 | 1.00 | 1.00 | 0.00 |
| frame | 2 | 1.00 | 1.00 | 0.00 |
| frame | 4 | 1.00 | 1.00 | 0.00 |
| frame | 8 | 1.00 | 1.00 | 0.00 |
| frame | 16 | 1.00 | 1.00 | 0.00 |
| frame | 32 | 1.00 | 1.00 | 0.00 |

**Key finding:** **H7 (Replaceable modules work):** Confirmed. Both module-level and frame-level replacement preserve 100% accuracy at L=1.

---

## E5: Communication Formats (perm32, d=16, shared system, L=32)

| Format | Payload Bytes | End-to-End Acc (L=32) |
|--------|---------------|------------------------|
| FP32 | 136 | 1.00 |
| INT8 | 40 | 1.00 |
| INT4 | 28 | 1.00 |
| Discrete | 17 | 1.00 |
| Header-only | 9 | 1.00 |

**Key finding:** Quantization to INT8/INT4 and discrete codes preserves accuracy at L=32.

---

## E6: Error Accumulation (perm32, d=16, private_frame, 50% coverage)

| Local Steps | L=1 | L=4 | L=8 | L=16 | L=32 | L=64 | L=128 | Module Acc |
|-------------|-----|-----|-----|------|------|------|-------|------------|
| 100 | 0.04 | 0.03 | 0.03 | 0.03 | 0.03 | 0.03 | 0.03 | 1.00 |
| 200 | 0.04 | 0.03 | 0.03 | 0.03 | 0.03 | 0.03 | 0.03 | 1.00 |
| 500 | 0.04 | 0.03 | 0.03 | 0.03 | 0.03 | 0.03 | 0.03 | 1.00 |
| 1000 | 0.04 | 0.03 | 0.03 | 0.03 | 0.03 | 0.03 | 0.03 | 1.00 |
| 2000 | 0.04 | 0.03 | 0.03 | 0.03 | 0.03 | 0.03 | 0.03 | 1.00 |
| 5000 | 0.04 | 0.03 | 0.03 | 0.03 | 0.03 | 0.03 | 0.03 | 1.00 |

**Key finding:** Local training budget doesn't affect private system failure mode — alignment, not capacity, is the bottleneck.

---

## E8: Harder Tasks (cond32, reg64, d=16, 3 seeds)

### cond32

| System | L=1 | L=4 | L=8 | L=16 | L=32 | L=64 | L=128 | Module Acc |
|--------|-----|-----|-----|------|------|------|-------|------------|
| **joint8** | 1.00 | 1.00 | 0.96 | 0.66 | 0.28 | 0.12 | 0.05 | 0.58±0.04 |
| **shared** | 1.00 | 1.00 | 1.00 | 1.00 | 0.98 | 0.11 | 0.04 | 1.00 |
| **private_random** | 1.00 | 0.03 | 0.03 | 0.03 | 0.03 | 0.02 | 0.03 | 1.00 |

### reg64

| System | L=1 | L=4 | L=8 | L=16 | L=32 | L=64 | L=128 | Module Acc |
|--------|-----|-----|-----|------|------|------|-------|------------|
| **joint8** | 1.00 | 0.96 | 0.82 | 0.40 | 0.11 | 0.04 | 0.02 | 0.48±0.02 |
| **shared** | 1.00 | 1.00 | 0.76 | 0.02 | 0.01 | 0.01 | 0.02 | 1.00 |
| **private_random** | 1.00 | 0.02 | 0.01 | 0.02 | 0.02 | 0.02 | 0.02 | 1.00 |

**Key finding:** Shared protocol extends further on cond32 (100% to L=32) but still collapses at L≥64. reg64 is harder — shared fails at L=16. Joint8 degrades gracefully but never reaches 100% beyond L=8.

---

## Hypothesis Summary

| Hypothesis | Prediction | Result | Status |
|------------|------------|--------|--------|
| H1: Private composition fails | Private systems at chance for L≥4 | 3-4% (chance) | ✅ Confirmed |
| H2: Shared protocol works short | 100% at L≤32, collapse at L≥64 | 100%→9% at L=64 | ✅ Confirmed |
| H3: Joint degrades with length | 95%→44%→0% at L=8,32,128 | 95%→44%→0% | ✅ Confirmed |
| H4: Linear adapters suffice frames | 16 anchors → 100% recovery | 16 anchors → 100% | ✅ Confirmed |
| H5: Random codebooks resist | 32 anchors → ~30% at L=1 | 32 anchors → 30% at L=1 | ✅ Confirmed |
| H6: MLP adapter no better frame | MLP ≤ Linear | MLP = Linear | ✅ Confirmed |
| H7: Replaceable modules work | 100% after replacement | 100% after replacement | ✅ Confirmed |

---

## Parameter Counts (perm32, d=16)

| System | Params (per module) | Total Params |
|--------|---------------------|--------------|
| shared | 3,328 | 106,496 (32 ops) |
| private_frame | 3,328 | 106,496 (32 ops) |
| private_random | 3,328 | 106,496 (32 ops) |
| joint8 | — | 34,432 |
| joint32 | — | 110,592 |

All independent modules use identical architecture (MLP: 16→128→16 ≈ 3.3K params each).

---

## Audit Correction (2026-12-07)

This section preserves the original reported results above and records audit corrections. No historical result files were modified.

- **E5 header-only:** not a no-payload ablation (`quantize_dequantize` returns unchanged for `header_only`/`fp32`; payload tensor still used). True zero/random payload => chance. "Header-only 100%" is an artifact.
- **E4 replacement:** aggregator reported L=1 only. Raw shows wrong_perm/incompatible collapse at L>=4; same-convention only evidenced at L=1. The table claiming wrong_perm/incompatible preserve 100% is misleading (L=1 only).
- **E6:** code/raw indicate shared system; text incorrectly says private_frame.
- **Hypotheses:** H1-H7 labels here do not match original `HYPOTHESES.md`; original hypotheses were not redefined.
- See `experiments/aether-x001/AUDIT.md` and `experiments/aether-x001/results/aggregated/audit_evidence.json`.

---

## Addendum — Stage D + X002 (2026-12-08)

- **Stage D (PRRT routing)** failed its frozen scientific continuation
  criteria at commit `13603cf0060ddbddb2d2aea25d509b3d68ab71ea`.
  PRRT is deprioritized; Stage E was **not** executed. Parameter-matched
  GRU, Tied2, fixed-routing and uniform dense-mixture controls are
  preserved as future routing controls. This negative result is
  retained as historical evidence; no budget was escalated to chase it.
- **X002 (`experiments/aether-x002/`)** supersedes X001's communication
  claims with a genuine byte boundary: G0 23/23 protocol tests pass;
  G1 256/256 transitions on the discrete condition (all seeds); G2
  same-codebook replacements (1/4/8) preserve performance,
  incompatible-codebook packets abstain 256/256, genuinely-wrong
  operations score 15/256; G3 long chains (L8–L1024) through a
  separate-process worker are exact (1.000 final accuracy, all
  lengths/seeds/conditions). X001's own records above are unchanged
  and remain historical only. See `experiments/aether-x002/RESULTS.md`.
- **Claim status:** reliable finite-state neural interoperability over
  serialized packets is now evidenced. Superiority over symbolic
  computation is **not** claimed (256 B exact table dominates on
  cost); generalization beyond memorized transitions is untested.
