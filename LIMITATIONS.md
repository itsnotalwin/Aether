# AETHER-X001 Limitations

**Commit:** `1ac3bf6c958f3c9364c883dafcbccc50ff230afb`  
**Date:** 2026-12-07

---

## Scope Limitations

### 1. Task Domain
- **Only 4 synthetic task families** (perm32, affine32, cond32, reg64) over a 32-element domain.
- No natural language, vision, or RL tasks tested.
- Task structure (permutations, affine maps) may favor compositional reasoning that doesn't generalize.

### 2. Model Scale
- **Tiny models only**: MLP (d→128→d) with ~3.3K params per module, d=16.
- No transformer, CNN, or larger MLP widths tested.
- Total system params: ~100K (32 modules) vs. millions in real systems.

### 3. Training Budget
- **2000 steps per module** (E2), 1000 steps joint (E2), 2000 steps adapters (E3).
- No learning rate sweeps, no early stopping, no architecture search.
- CPU-only, single-threaded; no GPU training.

### 4. Shared Protocol Design
- **Fixed ring codebook** (E2) or learned codebook (joint) — no protocol evolution.
- Codebook size = 32 (one vector per operation) — no capacity scaling tested.
- No communication noise during training (only eval in E5).

### 5. Independent Training Assumption
- Modules trained on **single-step** local objectives only.
- No multi-step local training, no curriculum, no auxiliary losses.
- "Perfect" module accuracy (100%) is a consequence of trivial local tasks.

---

## Methodological Limitations

### 6. No Statistical Rigor Beyond 5 Seeds
- 5 seeds per configuration; no confidence intervals, no multiple comparison correction.
- Paired deltas only within same seed; no cross-seed pairing for different systems.
- Effect sizes not reported (Cohen's d, etc.).

### 7. Single Random Seed for Codebook Initialization
- Shared codebook (ring) uses fixed seed=0.
- Private codebooks use fixed seeds per module.
- No sweep over codebook initialization.

### 8. Evaluation Set Size
- 256 programs per length per seed.
- No held-out test set separate from evaluation lengths.
- Lengths tested: 1, 4, 8, 16, 32, 64, 128 — gaps at L=2,3,5,6,7,9...

### 9. Adapter Training
- Linear adapters: closed-form ridge (λ=1e-3), no hyperparameter sweep.
- MLP adapters: 2000 steps, no early stopping, fixed architecture (d→64→d).
- Anchors sampled from training distribution only.

### 10. Replacement Experiment (E4)
- Only tests replacement at **L=1** (sanity check).
- No evaluation of replaced modules in longer compositions.
- "Frame" replacement swaps entire codebook — not a realistic partial-repair scenario.

---

## Negative / Null Results Not Fully Explored

### 11. Why Shared Collapses at L≥64
- Hypothesis: error accumulation in discrete codebook decoding.
- Not tested: continuous relaxation, larger codebooks, error-correcting codes, iterative refinement.

### 12. Why Joint8 Outperforms Shared at Medium Lengths (L=16-32)
- Joint8: 44% at L=32 vs Shared: 100% at L=32 but 9% at L=64.
- Joint learns end-to-end; shared has fixed protocol.
- Trade-off not characterized: when does end-to-end beat fixed protocol?

### 13. Private Random vs Private Frame Gap
- Both at chance for composition, but frame aligns with 16 anchors, random needs 32+ and still fails.
- Suggests **structure in latent space matters** — but not tested: other codebook structures (orthogonal, learned, product quantization).

### 14. Communication Format Robustness (E5)
- Only tested at L=32 (where shared works).
- No test at L=64/128 where shared fails — quantization might behave differently under error accumulation.

### 15. Error Accumulation (E6)
- Private systems already at chance — can't measure degradation.
- No test on shared system where errors would accumulate.
- "Coverage" parameter (50%) not swept.

---

## Reproducibility Limitations

### 16. Hardware / Software Dependencies
- Results depend on PyTorch 2.15 CPU, NumPy random state, Python hash randomization.
- No Docker container, no pinned dependency versions beyond `requirements.txt`.
- `torch.set_num_threads(1)` but BLAS threading may vary.

### 17. No Pre-computed Checkpoints Published
- Raw JSON results included (234 files, ~1.2 MB).
- No model weights saved (by design — R0 constraint).
- Re-running requires full training (≈30 min on i5-9400F).

### 18. Git History
- Single commit for experimental plan; implementation commits not separately tracked.
- Worktree on `research/aether-x-001` branch; main branch unchanged.

---

## Claim Boundaries

**This work does NOT claim:**
- Novelty of modular composition, model stitching, or emergent communication (see prior art in EXPERIMENT-PLAN.md).
- Superiority over end-to-end training (joint8 outperforms shared at L=32).
- Scalability to real-world tasks or larger models.
- That 16 anchors is a universal constant (depends on d, task, codebook).
- That linear adapters are optimal (only tested 2 adapter types).

**This work DOES demonstrate:**
- A controlled measurement framework for independent module composition.
- Quantitative failure modes: alignment bottleneck, length collapse, codebook structure sensitivity.
- Reproducible baselines for future protocol/architecture improvements.

---

## Addendum — X002 scope limits (2026-12-08)

These apply to `experiments/aether-x002/` (full text there in
`LIMITATIONS.md`): interoperability is conditional on a shared frozen
codebook; the 32-state benchmark is fully enumerated in training, so
exactness is finite-state memorization composed by induction, not
generalization; the different-codebook adapter score (0.833) is
in-sample; G3 continuous conditions re-snap per hop via the driver's
index reconstruction; transport is local pipes, not a network. The
Stage D PRRT negative result and the prohibition on budget escalation
stand. No superiority over symbolic computation is claimed anywhere.