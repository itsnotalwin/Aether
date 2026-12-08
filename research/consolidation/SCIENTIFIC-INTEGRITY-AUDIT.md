# Scientific Integrity Audit (2026-12-07)

Method: every corrected claim was checked against raw JSON aggregates and source code on the cited branches. Earlier summaries (consolidation docs, RESULTS.md texts) were treated as claims to verify, not evidence.

## Confirmed corrections (verified this pass)

1. **R1.E3 follow-up is exploratory, not confirmatory** (C-01). Frozen plan: 3,000 steps + 6,000-step replication, ~26 h/300 runs, only 5/10 converge at 1,200 (`RESULTS.md:128-135`). Records carry `"status":"exploratory"`.
2. **SCRB parity advantage failed to reproduce** (C-02): exploratory 0.999 (seeds 0–4) → follow-up 0.854 bimodal `[1,1,0.521,1,1,1,1,0.498,1,0.520]`; scrb−gru_matched −0.146 ± 0.074 stable-negative.
3. **PRRT vs matched GRU**: parity −0.343 ± 0.075, carry8 −0.318 ± 0.026 (stable losses); compose +0.277 ± 0.008 (stable win). Learned−fixed sign-MIXED everywhere. `conf_aggregated.json` cells/contrasts, n=10 paired seeds 10–19.
4. **Compose task confounded** (C-08): target = length offset + zero-count mod 6 (`data.py:50-57,169-173`).
5. **R1.E3 RESULTS §12 relabels hypotheses**: "H2 falsified" tests original H3; "H6 falsified" overstates original H6 (partial graceful degradation is partially supported — 25% masks 0.762→0.865). X001 RESULTS permutes H1–H7 similarly. See HYPOTHESIS-REGISTRY.md.
6. **X001 E5 packet sizes**: FP32 73 B, INT8 29 B, INT4 21 B, discrete 10 B incl. 9-byte header (`e5_summary.json`). INT8/INT4 L32 collapse (6.64%/2.99%). Header-only is an artifact (`quantize_dequantize` returns tensor unchanged; L64/L128 ≈ FP32).
7. **X001 discrete L128=100% is snap-assisted, in-process**: receiver-side codebook argmax (`systems.py:_channel`); no serialize→deserialize runtime exists.
8. **X001 replacement is not same-convention** (C-14/C-15): `runner.py:150-187` copies module + codecs + repr_id; wrong_perm trains on the same deterministic `perm32` (seed 888). Original H5 untested. E4 aggregates report L1 only.
9. **X001 E3 saved grid is linear-only** (16/16 keys `"kind":"linear"`); MLP row in RESULTS.md has no aggregate evidence.
10. **X001 E6 is shared-system** (`runner.py:224` builds `NeuralSystem(task,'shared',…)`; keys `…_covNone`, coverage=null) — "private_frame @ 50% coverage" text is wrong.
11. **R1.E4 = infrastructure only**: 36 tests pass, 0 training runs, no training loop in `src/`. Stage-B shortcut gate rejects `perm_s3` + `carry_chain` — reconcile HANDOFF table vs plan text before Stage C.

## Causes NOT established

- Why PRRT underperforms: representation incompatibility is one hypothesis among several (1,200-step budget, soft-train/argmax-eval mismatch `models.py:51-80`, 2-hop vs 1-hop compute confound). No isolation experiment exists. Do not present as diagnosed.
- Why learned routing wins on `compose`: task is bag-computable; mechanism unexplained. Treat as lead only.
- Whether discrete payloads survive genuine byte-only transfer: untested (no runtime).

## Claims to retire (do not repeat)

- "SCRB beats all baselines on parity" (exploratory only; falsified on fresh seeds).
- "E3 confirmatory complete" / "confirmatory" for the 300-run grid.
- "Module replacement works" without L≥2 evidence and same-convention protocol.
- "Header-only 9 B retains accuracy" (artifact).
- "MLP adapter no better than linear" (no MLP evidence saved).
- Any novelty/efficiency/benchmark-superiority or WAN fault-tolerance claim (AGENTS.md rule; no matched FLOP/latency/memory measurement — R1.E3 `peak_rss_kb=0` is a failed Windows measurement, not zero memory).

## Evidence gaps (missing ≠ reconstructed)

- R1.E2 raw JSON: absent from GitHub by the doc's own statement (SHA-256 recorded in doc only). R1.E0/E1 per-run JSON not committed; doc aggregates/seeds only.
- R1.E4: no runs at all. X001 E7: not executed.

## What survives (bounded)

- Encoder-removal attribution: `tied` (3.7k) and param-matched GRU solve parity where 14.7k-param learned routing often does not — at stated tasks/budgets/seeds.
- X001 orig. H2: private composition at chance (≤15% L4); shared codebook composes to L32 with snap.
- X001 orig. H4 (linear): 16-anchor frame alignment recovers L8 composition (snap-on, d=16, perm32).
- Discrete+ snap stability to L128 in-process (3 seeds) — pending byte-only retest.
