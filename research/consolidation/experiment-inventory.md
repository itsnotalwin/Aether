# Experiment Inventory

Complete catalog of all experiments across both AETHER tracks.

## R1.E3 — Encoder-Free Packet-Routed Computation (deepseek-aether-001)

**Status:** Exploratory + 1,200-step exploratory follow-up (NOT confirmatory; see CLAIM-EVIDENCE-MATRIX.md C-01)
**Commit:** `66f3976` (R1.E3 complete)
**PR:** #1 (OPEN)

### Exploratory Grid
- **Runs:** 400 (10 kinds × 8 tasks × 5 seeds)
- **Budget:** 800 steps, batch 32, width 24, modules 4, hops 2
- **Tasks:** parity, modadd, state, resetfree, recall, compose, multop, graph
- **Architectures:** learned, learned_soft, fixed, random, scrb, gru, gru_matched, tied, tied_matched, rim
- **Results:** 717 JSON files in `experiments/r1e3/results/`

### Follow-up Grid (exploratory, 1,200 steps — frozen plan was 3,000 + 6,000-step replication)
- **Runs:** 300 (10 kinds × 3 tasks × 10 seeds)
- **Budget:** 1200 steps (deviation from frozen 3000-step plan)
- **Tasks:** parity, compose, carry8
- **Seeds:** 10–19 (fresh paired)
- **Commit:** `66f3976` (same as R1.E3 complete)
- **Results:** `results/conf_*.json` + `results/conf_aggregated.json`

### Key Results
| Finding | Status |
|---|---|
| SCRB beats all baselines on parity | ❌ Exploratory only (0.999, seeds 0–4); follow-up 0.854 bimodal, gru_matched = 1.000 |
| Learned routing wins only on compose | ✅ +0.277 over gru_matched, stable 10/10 seeds |
| Learned routing does NOT beat fixed reliably | ❌ MIXED on all tasks |
| No parameter-matched advantage for PRRT | ❌ Loses to gru_matched on parity/carry8 |
| No full fault tolerance | ❌ Complete unavailability = chance (0.494–0.543) |
| modadd/multop unsolved by all architectures | ❌ Best 0.102 vs majority 0.116 |
| graph is degenerate | ❌ Majority = 1.0 |
| 800-step budget under-trains PRRT ~2.5× | ⚠️ 0.514 @400 → 1.000 @2000 |

---

## R1.E4 — Corrected Infrastructure (deepseek-aether-001)

**Status:** Validation gates complete; no training runs
**Commit:** `de419e8` (R1.E4 corrected models + tests)
**PR:** Not yet pushed

### What's Corrected from R1.E3
| Defect | Fix |
|---|---|
| Learned routing train/inference mismatch | Hard argmax at inference |
| Fixed routing visitation bug | Mod 16 cyclic visitation |
| Module zero forced restoration | Abstention with zero logits |
| RIM shared competition key | Distinct mechanism queries |
| RIM shared state | Independent latent/per-ex |
| SCRB halting no gradients | ACT with proper halting gradient |
| SCRB no cell communication | Per-cell GRU with message passing |
| Runner filename-only reuse | Full canonical config hash |

### Validation Gates
- **Stage A:** 36 regression tests — ALL PASS
- **Stage B:** 10 tasks × independent reference solvers — ALL VERIFIED (100% exact match)
- **Stage C:** Not started (pending protocol freeze)
- **Stage D:** Not started
- **Stage E:** Not started

### Key Hypotheses (H1–H10)
See `experiments/r1e4/HYPOTHESES.md` for full definitions.

### Missing Documentation
- ARCHITECTURE.md (not yet written)
- CONTRIBUTION.md (not yet written)
- LIMITATIONS.md (not yet written)
- RESULTS.md (not yet written)

---

## AETHER-X001 — Independent Module Composition (aether-x-001)

**Status:** Complete (E1–E6, E8 executed; E7 not executed)
**Commit:** `4c31a7a` (AETHER-X001 audit)
**PR:** #2 (OPEN)

### Experiments Executed

| Experiment | Task | Systems | Seeds | Configs | Raw Files | Status |
|---|---|---|---|---|---|---|
| E1 | perm32 | shared | 1 | 1 | 1 | ✅ Complete |
| E2 | perm32, affine32 | shared, private_random, private_frame | 5 | 6 | 30 | ✅ Complete |
| E3 | perm32 | private_frame, private_random | 5 | 16 | 80 | ✅ Complete |
| E4 | perm32 | shared (replace ops) | 5 | 12 | 60 | ✅ Complete |
| E5 | perm32 | shared | 3 | 5 | 15 | ✅ Complete |
| E6 | perm32 | shared (misreported as private_frame) | 5 | 6 | 30 | ✅ Complete |
| E7 | — | — | — | — | — | ❌ Not executed |
| E8 | cond32, reg64 | shared, private_random, joint8 | 3 | 6 | 18 | ✅ Complete |
| **Total** | | | | **52** | **234** | |

### Key Results
| Finding | Status |
|---|---|
| Private composition fails (chance at L≥4) | ✅ Confirmed (H1) |
| Shared protocol works short (100% at L≤32) | ✅ Confirmed (H2) |
| Shared collapses at L≥64 (~9-10%) | ✅ Confirmed (H2) |
| Joint baseline degrades smoothly (95%→44%→0%) | ✅ Confirmed (H3) |
| Linear adapters restore frame alignment (16 anchors) | ✅ Confirmed (H4) |
| Random codebooks resist alignment (32 anchors, ~30% at L=1) | ✅ Confirmed (H5) |
| MLP adapter no better than linear for frame | ❌ Unsupported — saved E3 grid is linear-only (16/16) |
| Module replacement works at L=1 | ❌ Not same-convention (codecs copied with donor); orig. H5 untested |
| Header-only 100% is an artifact | ⚠️ Audit correction |
| Wrong_perm/incompatible replacement collapses at L≥4 | ⚠️ Audit correction |
| E6 system mismatch (shared, not private_frame) | ⚠️ Audit correction |

### Audit Corrections (from `4c31a7a`)
1. Header-only 100% accuracy is an artifact — payload tensor still carries state
2. L32→L64 collapse is consistent with accumulated continuous drift
3. E4 replacement aggregation only reports L=1; long-length replacement collapses
4. E6 text says private_frame but code/raw files show shared system
5. H1-H7 labels in RESULTS.md do not match original HYPOTHESES.md

---

## Cross-Track Comparison

| Dimension | R1.E3 | R1.E4 | AETHER-X001 |
|---|---|---|---|
| Stage | Complete | Validation only | Complete |
| Training runs | 700 (400+300) | 0 | 234 |
| Tasks | 8 (R1.E3) + 3 (confirmatory) | 10 (new) | 4 task families |
| Architectures | 10 kinds | 5+ (corrected) | 7 systems |
| Key insight | Weight sharing/matched GRU > routing on parity; SCRB edge did not reproduce | Infrastructure ready, no data yet (2 defects open) | Alignment is the bottleneck |
| Open questions | 6000-step replication; PRRT failure cause unisolated | Stage C screening (blocked on pipeline) | E7; genuine replacement; byte-only channel |