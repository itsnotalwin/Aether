# Claim–Evidence Matrix (corrected 2026-12-07)

Verdicts: **Supported** (aggregate/code-verified, bounded), **Unsupported** (no/insufficient evidence), **Falsified** (evidence contradicts), **Misstated** (earlier text wrong; correction given). "Bounded" = valid only for stated tasks/budgets/seeds.

| ID | Claim | Verdict | Evidence (verify here) |
|---|---|---|---|
| C-01 | R1.E3 300-run grid is completed confirmatory research | **Misstated → exploratory follow-up** | `RESULTS.md:128-135` (1,200 steps vs frozen 3,000; 6,000-step replication not run; 5/10 converge). Records: `"status":"exploratory"`, `config.steps=1200`. |
| C-02 | SCRB is strongest on parity (0.999) | **Falsified on fresh seeds; exploratory only** | Exploratory agg: 0.999 (seeds 0–4). Follow-up agg: 0.854 bimodal; scrb−gru_matched −0.146±0.074 stable. `conf_aggregated.json` cells/contrasts. |
| C-03 | Learned routing beats fixed/random generally | **Falsified** | learned−fixed sign-MIXED all tasks; learned−random stable only on compose (+0.263±0.009). |
| C-04 | PRRT beats parameter-matched GRU | **Falsified except compose** | parity −0.343±0.075, carry8 −0.318±0.026, compose +0.277±0.008 (all stable, n=10). |
| C-05 | Representation incompatibility causes PRRT failure | **Unsupported** (not isolated) | Competing causes unexcluded: 1,200-step budget (only 5/10 converge), soft-train/argmax-eval mismatch (`r1e3/models.py:51-80`), hop confound (PRRT 2 hops vs tied 1). |
| C-06 | Complete module-unavailability fault tolerance | **Falsified** | chance 0.494–0.543 under complete removal; module-0 emergency fallback in R1.E3 (`models.py:46`) further invalidates "complete" tests. Partial (25%) mask gains are real but modest (0.762→0.865 exploratory). |
| C-07 | Genuine module specialization | **Unsupported** | Routing entropy ≠ specialization; essential subsets seed-dependent (original H7 test). No swap/duplicate functional evidence. |
| C-08 | R1.E3 compose task measures order-sensitive composition | **Misstated** | `data.py:50-57,169-173`: target = length offset + zero-symbol count mod 6 — length/bag-computable. Compose win must be re-tested on R1.E4 tasks. |
| C-09 | R1.E4 has validated scientific comparisons; Stage A/B "complete" → ready to train | **Misstated** | 36 tests pass, 0 training runs, no training loop in `src/`. Stage-B shortcut gate: `perm_s3` + `carry_chain` fail order-sensitivity (HANDOFF) yet plan text treats gate as passed — reconcile before Stage C. |
| C-10 | X001 E5: INT8/INT4/discrete preserve 100% at L32 | **Misstated** | Aggregate: INT8 6.64%, INT4 2.99% at L32 (collapse by L16–L32). FP32/discrete 100% at L32 only. |
| C-11 | Packet sizes (d16 incl. header): FP32 73 B, INT8 29 B, INT4 21 B, discrete 10 B | **Supported** | `e5_summary.json` `payload_bytes.total_bytes`; `packets.py` HEADER_BYTES=9. (Earlier RESULTS 136/40/28/17/9 are wrong.) |
| C-12 | Discrete 100% at L128 proves byte-efficient communication | **Unsupported as stated** | True in-process with live-codebook snap correction (3 seeds). No serialize→deserialize runtime; receiver uses shared codebook object. Needs X002 (Next-C). |
| C-13 | Header-only (9 B) retains accuracy → near-free communication | **Misstated/invalid** | `quantize_dequantize` returns tensor unchanged for header_only; L64/L128 actually collapse (0.100/0.029) ≈ FP32. Artifact. |
| C-14 | Same-convention replacement preserves accuracy (orig. H5) | **Unsupported (not tested)** | `runner.py:150-187` copies codecs+repr_id with the module; different seeds/init; aggregation L1-only. |
| C-15 | wrong_perm control = different permutation | **Misstated** | Trains on same deterministic `perm32` task, seed 888 (`runner.py:168`). |
| C-16 | MLP adapter ≥ linear (or "no better") | **Unsupported** | Saved E3 grid: 16/16 linear. No MLP aggregate rows exist. |
| C-17 | E6: private_frame, 50% coverage | **Misstated** | Code builds `shared`; keys `…_covNone`, coverage=null. E6 measures local-steps effect on shared system only. |
| C-18 | Private modules compose without alignment | **Falsified** (bounded: perm32/affine32, d16) | E2: private ≈ chance at L≥4 despite ≈100% single-step. Original H2 supported. |
| C-19 | Shared codebook composes to L32 | **Supported (bounded, snap-on eval)** | E2/E5: 100% ≤L32, collapse ≥L64 without snap/discrete correction. Codebook supervision confound applies (orig. H3). |
| C-20 | Linear frame alignment, 16 anchors → recovery | **Supported (bounded)** | E3 linear: private_frame a16 L8=1.00 (snap-on). Random a16 L8=0.032. Generalization beyond d16/perm32 untested. |
| C-21 | Any novelty / efficiency / benchmark superiority / WAN fault tolerance / publishable positive result | **Unsupported** | No FLOP/latency/memory-matched measurement (R1.E3 `peak_rss_kb=0`; X001 byte counts are accounting, not timed transfer). Per AGENTS.md, do not claim. |

## Hypothesis-numbering reconciliation (see HYPOTHESIS-REGISTRY.md)

R1.E3 RESULTS §12 labels: "H2" = original H3 test; "H6 falsified" conflates original H6 (partial graceful degradation — **partially supported** at 25% masks) with a stronger complete-unavailability claim original H6 never made. X001 RESULTS H1–H7 permute original X001 H1–H7. Always cite original IDs + registry mapping.
