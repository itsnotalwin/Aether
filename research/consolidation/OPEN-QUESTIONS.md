# Open Questions (2026-12-07)

## Routing (R1.E3/R1.E4)

1. Why does PRRT lose to param-matched GRU on parity/carry8 but win on (confounded) compose? Candidates: 1,200-step under-training (only 5/10 converge), soft-train/argmax-eval mismatch, 2-hop vs 1-hop compute confound, router expressiveness, representation incompatibility. None isolated.
2. Does PRRT's compose advantage survive on a genuinely order-sensitive task (R1.E4 `registers2`/`routing`) with matched hops and corrected inference? This is the single most informative next run (Experiment B).
3. Is SCRB's parity bimodality (`[1,1,0.52,1,1,1,1,0.50,1,0.52]`) seed luck, halting pathology, or ACT-training instability? Needs seed-level diagnosis before any SCRB claim.
4. What is true module specialization? No functional swap/duplicate test exists (orig. H7). Routing entropy is not evidence.
5. Does graceful degradation at 25% removal (partially supported) extrapolate to realistic failure models, or is it an artifact of the module-0 emergency fallback in R1.E3 (`models.py:46`, removed in R1.E4)?

## Composition/alignment (X001)

6. Does linear frame alignment generalize beyond d=16/`perm32` with snap-on eval? Untested: other widths, MLP adapters (no saved evidence), snap-off transfer.
7. Is discrete+current-codebook-snap stability at L128 an artifact of sharing the codebook object at eval time? Requires byte-only channel (Experiment C).
8. What does genuine same-convention replacement cost at L8/L32 (orig. H5 thresholds ≤2 pp/≤5 pp)? Untested — codecs were copied with the donor module.
9. Why does INT8 collapse by L16–L32 while discrete holds? Quantization error accumulation vs codebook snapping needs a controlled sweep (Experiment E).

## Engineering

10. R1.E4 deterministic route: `token[:,0]` first-token bug (`models.py:150`) + float-embedding modulo in `_route` (`:111`) — intended semantics must be defined (per-step token IDs from data pipeline) before any fixed-routing comparison.
11. Checkpointing: data-generator RNG state (`tasks.py:64-69` caller generators) not persisted — resume correctness unproven.
12. Stage-B gate: `perm_s3`/`carry_chain` rejected as order-sensitive probes vs plan text treating gate as passed — owner decision needed on task set for Stage C.
13. Packet header `op_id`/`step` 1-byte fields wrap past 255 (`packets.py` `<BBHHBBB`) — limit or widen before long-chain runs.
14. Clean-machine reproduction: no track has been reproduced off the original host; README/run instructions for R1.E4 are unwritten (ARCHITECTURE/CONTRIBUTION/LIMITATIONS/RESULTS missing).

## Methodology

15. Frozen-protocol discipline: the 1,200-step deviation was documented honestly in RESULTS.md but still relabeled "confirmatory" in downstream summaries. Future runs need pre-registered budgets and a hard rule: no completed-confirmatory language without the frozen replication.
16. Hypothesis-ID hygiene: RESULTS.md files permute IDs vs frozen HYPOTHESES.md in both tracks. Adopt HYPOTHESIS-REGISTRY.md mapping as canonical; fix RESULTS texts or annotate.
