# AETHER-X001 Contribution Statement

**Commit:** `1ac3bf6c958f3c9364c883dafcbccc50ff230afb`  
**Date:** 2026-12-07

---

## What This Work Adds

### 1. Controlled Measurement Framework
A complete, reproducible experimental pipeline for testing **independent neural module composition via standardized latent communication**, including:
- 4 well-defined synthetic task families with exact solvers and validation
- 3 independent module architectures (shared codebook, private random codebook, private orthogonal frame)
- Joint end-to-end baselines (joint8, joint32)
- Linear/MLP adapter alignment with varying anchor counts
- Module/frame replacement protocols
- Communication format quantization (FP32/INT8/INT4/discrete)
- Error accumulation across local training budgets
- Automated aggregation with per-seed statistics

### 2. Quantitative Findings (Not Claims of Novelty)

| Finding | Evidence |
|---------|----------|
| **Alignment is the bottleneck, not capacity** | Private modules achieve 100% single-step accuracy but 3-4% compositional accuracy |
| **Shared discrete protocol works for short programs** | 100% at L≤32, collapses to ~9% at L=64 |
| **Joint end-to-end degrades smoothly but never reaches 100%** | 95%→44%→0% at L=8,32,128 |
| **Orthogonal frames align with few anchors (16); random codebooks resist** | Frame: 100% at 16 anchors; Random: ~30% at 32 anchors, L=1 only |
| **Linear adapters suffice for frame alignment** | MLP adapter matches linear; no advantage |
| **Modules are replaceable without retraining** | 100% accuracy after module/frame swap at L=1 |
| **Quantization to INT8/INT4 preserves accuracy at working lengths** | 100% at L=32 for all formats |

### 3. Experimental Rigor
- **Pre-registered plan** (EXPERIMENT-PLAN.md v1.0, frozen before training)
- **Falsification criteria** for 7 hypotheses (HYPOTHESES.md)
- **5 seeds** per configuration, per-seed reporting
- **Exact solvers** for all tasks — no label noise
- **Runtime leakage boundary enforced** — neural system never sees symbolic state
- **Parameter accounting** — all systems matched at ~3.3K params/module

### 4. Open Artifacts
- Complete source code (14 Python files, ~2,500 lines)
- Raw results (234 JSON files, per-seed, per-config)
- Aggregated summaries (7 JSON files)
- Pre-registered plan, hypotheses, architecture, protocol specs
- Reproduction commands in HANDOFF.md

---

## Relationship to Prior Art

This work **does not claim novelty** for:
- Modular neural composition (Alet et al. 2018, Goyal et al. 2021)
- Model stitching / representation alignment (Bansal et al. 2021, Moschella et al. 2022)
- Emergent communication / shared workspace (Lazaridou et al. 2020, Goyal et al. 2021)
- Discrete latent communication (various VQ-VAE, codebook literature)

**What differs:** A controlled, pre-registered measurement of *failure modes* when independently trained modules compose through a *fixed, standardized protocol* — isolating alignment from capacity, and quantifying the length-collapse phenomenon under controlled conditions.

---

## Intended Use

This framework serves as:
1. **Baseline benchmark** for future protocol/architecture improvements (e.g., learned protocols, error-correcting codes, iterative decoding)
2. **Reproducible testbed** for alignment methods (adapters, stitching, relative representations)
3. **Pedagogical reference** for modular composition failure modes
4. **Negative result preservation** — private composition fails despite perfect modules; shared protocol collapses at length

---

## What This Is Not

- A scalable solution for real-world tasks
- A novel architecture or training method
- A claim that discrete latent communication is fundamentally limited (only tested one protocol design)
- A replacement for end-to-end training (joint8 outperforms at medium lengths)