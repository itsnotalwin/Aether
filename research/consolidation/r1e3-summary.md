# R1.E3 Summary — Encoder-Free Packet-Routed Computation

**Branch:** `research/deepseek-aether-001`
**Commit:** `66f3976` (R1.E3 complete)
**PR:** #1 (OPEN)
**Status:** Exploratory + 1,200-step exploratory follow-up (NOT confirmatory — frozen plan was 3,000 steps + 6,000-step replication; see CLAIM-EVIDENCE-MATRIX.md C-01)

## What Was Tested

Encoder-free packet routing: 10 model kinds (learned, learned_soft, fixed, random, scrb, gru, gru_matched, tied, tied_matched, rim) across 8 tasks (parity, modadd, state, resetfree, recall, compose, multop, graph), 5 exploratory seeds + 10 confirmatory paired seeds.

## Key Numbers

| Metric | Value |
|---|---|
| Exploratory runs | 400 (10 kinds × 8 tasks × 5 seeds, 800 steps) |
| Follow-up runs (exploratory, 1,200 steps) | 300 (10 kinds × 3 tasks × 10 seeds, seeds 10–19) |
| Total compute | 3817 s exploratory + 122.2 min follow-up |
| Best architecture (parity, exploratory) | SCRB: 0.999 L32, 0.997 L128 (seeds 0–4, 800 steps) — **did not reproduce on fresh seeds: 0.854 bimodal at 1,200 steps; gru_matched = 1.000** |
| Best architecture (compose) | learned: 0.427/0.481 L32/L128 (14.7k params, 28.4 s/run) |
| PRRT vs gru_matched parity | −0.343 ± 0.075 (stable, 10/10 seeds) |
| PRRT vs gru_matched compose | +0.277 ± 0.008 (stable, 10/10 seeds) |
| Complete unavailability | 0.494–0.543 (chance) for PRRT; 1.000 for SCRB |

## Critical Findings

1. **SCRB's parity advantage did not reproduce.** Exploratory 0.999 (seeds 0–4) → follow-up 0.854 bimodal `[1,1,0.52,1,1,1,1,0.50,1,0.52]` (seeds 10–19); scrb − gru_matched = −0.146 ± 0.074 (stable loss). Do not cite SCRB as strongest.
2. **Learned routing only wins on compose.** The +0.277 gap over gru_matched is stable across all 10 seeds; no other task shows a reliable learned > fixed advantage.
3. **800-step budget under-trains PRRT ~2.5×.** Parity goes from 0.514 @400 steps to 1.000 @2000 steps. Single-budget comparisons measure optimization speed as much as capability.
4. **No parameter-matched advantage.** PRRT loses to gru_matched on parity (−0.343) and carry8 (−0.318); wins only compose (+0.277).
5. **Weight sharing beats routing on parity.** `tied` (3.7k params, 4.0 s) reaches 0.985 while PRRT (14.7k params, 28.4 s) reaches 0.657.
6. **No full fault tolerance.** Complete module unavailability = chance for PRRT. SCRB's robustness is weight-sharing, not module-level fault tolerance.
7. **modadd and multop unsolved by all architectures.** graph is degenerate (majority = 1.0).

## Hypotheses Outcomes

RESULTS.md §12 permutes IDs vs frozen HYPOTHESES.md. Canonical mapping: HYPOTHESIS-REGISTRY.md. Summary: original H3 (PRRT beats matched GRU) falsified except confounded compose; original H4 (SCRB strongest) falsified on fresh seeds; original H6 (graceful degradation) partially supported at 25% masks — RESULTS "H6 falsified" overstates it; specialization (original H7) unsupported.

## Known Defects (R1.E3 code, corrected in R1.E4)

- Learned routing train/inference mismatch (soft gates train, argmax eval)
- Fixed routing visitation bug (hop index, not token position)
- Module zero forced restoration (cannot support complete unavailability claim)
- RIM shared competition key (no meaningful mechanism competition)
- RIM shared state (eliminates independence the control should test)
- SCRB halting no gradients (ponder penalty cannot teach halting parameters)
- SCRB no cell communication (shared input/mean readout, not genuine communication)
- Runner filename-only reuse (can silently mix configurations)
- Result durability (direct JSON write, interrupted writes corrupt evidence)
- Memory accounting (Windows process memory returns zero)

## What R1.E4 Fixes

Most defects above are corrected in R1.E4 (`de419e8`), but two remain open: deterministic route passes the first token at every step (`models.py:150`), and checkpoints do not persist the independent data-generator RNG (REPRODUCIBILITY-AUDIT.md). R1.E3 code remains unchanged and is preserved as historical exploratory evidence.