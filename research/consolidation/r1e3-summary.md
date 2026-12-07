# R1.E3 Summary — Encoder-Free Packet-Routed Computation

**Branch:** `research/deepseek-aether-001`
**Commit:** `66f3976` (R1.E3 complete)
**PR:** #1 (OPEN)
**Status:** Complete (exploratory + confirmatory)

## What Was Tested

Encoder-free packet routing: 10 model kinds (learned, learned_soft, fixed, random, scrb, gru, gru_matched, tied, tied_matched, rim) across 8 tasks (parity, modadd, state, resetfree, recall, compose, multop, graph), 5 exploratory seeds + 10 confirmatory paired seeds.

## Key Numbers

| Metric | Value |
|---|---|
| Exploratory runs | 400 (10 kinds × 8 tasks × 5 seeds, 800 steps) |
| Confirmatory runs | 300 (10 kinds × 3 tasks × 10 seeds, 1200 steps) |
| Total compute | 3817 s exploratory + 122.2 min confirmatory |
| Best architecture (parity) | SCRB: 0.999 L32, 0.997 L128 (3.8k params, 4.5 s/run) |
| Best architecture (compose) | learned: 0.427/0.481 L32/L128 (14.7k params, 28.4 s/run) |
| PRRT vs gru_matched parity | −0.343 ± 0.075 (stable, 10/10 seeds) |
| PRRT vs gru_matched compose | +0.277 ± 0.008 (stable, 10/10 seeds) |
| Complete unavailability | 0.494–0.543 (chance) for PRRT; 1.000 for SCRB |

## Critical Findings

1. **SCRB is the strongest positive result.** Shared-weight blackboard computation beats all baselines on parity at 1/4 the params and 1/7 the training time of PRRT.
2. **Learned routing only wins on compose.** The +0.277 gap over gru_matched is stable across all 10 seeds; no other task shows a reliable learned > fixed advantage.
3. **800-step budget under-trains PRRT ~2.5×.** Parity goes from 0.514 @400 steps to 1.000 @2000 steps. Single-budget comparisons measure optimization speed as much as capability.
4. **No parameter-matched advantage.** PRRT loses to gru_matched on parity (−0.343) and carry8 (−0.318); wins only compose (+0.277).
5. **Weight sharing beats routing on parity.** `tied` (3.7k params, 4.0 s) reaches 0.985 while PRRT (14.7k params, 28.4 s) reaches 0.657.
6. **No full fault tolerance.** Complete module unavailability = chance for PRRT. SCRB's robustness is weight-sharing, not module-level fault tolerance.
7. **modadd and multop unsolved by all architectures.** graph is degenerate (majority = 1.0).

## Hypotheses Outcomes

- H1 (encoder removal enables attribution): Partially supported — modules carry computation on parity/compose, but tied also solves parity.
- H2 (modules perform useful transitions): Supported on state/resetfree/recall (1.000 for all); not unique to PRRT.
- H3 (learned > fixed): Falsified — MIXED on all tasks.
- H4 (parameter-matched advantage): Falsified — PRRT loses to gru_matched on parity/carry8.
- H5 (length generalization): Supported for solved tasks; no new learning at longer lengths.
- H6 (topology-aware training → resilience): Partially supported — improves 25%-mask accuracy but complete unavailability stays at chance.
- H7 (genuine specialization): Falsified — seed-dependent, not stable.
- H8 (adaptive depth helps): Not tested in confirmatory grid.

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

All 8 defects above are corrected in R1.E4 (`de419e8`). R1.E3 code remains unchanged and is preserved as historical exploratory evidence.