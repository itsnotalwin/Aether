# Publication Readiness (2026-12-07)

**Verdict: not ready.** The corrected record is a solid *negative/infrastructure* result set, not a publishable positive claim. Do not submit novelty, efficiency, or benchmark-superiority claims (repo AGENTS.md rule) on current evidence.

## What exists

- A verified negative result: learned packet routing (PRRT) does not beat parameter-matched GRU or weight-shared `tied` on parity/carry8 at 1,200 steps; an apparent SCRB advantage (0.999) did not reproduce on fresh seeds (0.854 bimodal).
- One stable positive lead: PRRT compose win (+0.277 ± 0.008, 10/10 seeds) — but the R1.E3 `compose` task is bag-computable and routing had train/inference mismatch + hop confound. Unexplained, confounded, needs re-test on valid tasks.
- X001: clean demonstration that independently trained modules compose at chance while alignment (linear, 16 anchors, snap-on eval) recovers composition on `perm32`. Bounded to finite-state memorization tasks.
- R1.E4: corrected infrastructure + 36 passing validation tests, 0 training runs.

## Blockers to any publishable claim

1. No completed frozen-protocol confirmatory run (R1.E3 frozen plan was 3,000 steps + 6,000-step replication; executed grid is 1,200-step exploratory follow-up).
2. No executable R1.E4 training pipeline; deterministic-route token bug unfixed; checkpoint RNG incomplete.
3. No byte-only communication runtime — discrete-efficiency claims are in-process accounting + live-codebook snap.
4. No matched-compute (FLOPs/latency/memory) measurement anywhere; R1.E3 memory field is a failed Windows measurement (`peak_rss_kb=0`).
5. Single-machine, single-implementation evidence; no independent reproduction.
6. Tasks are finite-state memorization probes; no held-out generalization (widths/graphs/programs) yet.

## Minimum bar before submission (see NEXT-EXPERIMENTS.md)

Experiments A–C complete with frozen protocols and fresh paired seeds; per-seed reporting with paired CIs/effect sizes; matched params **and** inference MACs; convergence/failure counts; clean-machine reproduction. A negative-results paper ("learned routing underperforms matched baselines; alignment is the bottleneck") is conceivable after A+B, but only with the corrected record as the text — earlier summaries must not be reused.

## Venue-independent framing guidance

- Lead with the corrected negative findings and the attribution-device value of encoder removal.
- Present hypotheses with original IDs (HYPOTHESIS-REGISTRY.md); flag RESULTS.md relabeling explicitly.
- Distinguish dense routing training cost from sparse inference cost in every efficiency sentence (AGENTS.md rule).
- Preserve negative results in the manuscript; do not bury the SCRB non-reproduction.
