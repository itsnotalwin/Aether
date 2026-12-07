# Research Roadmap (2026-12-07)

## Where the program stands

- **Done (corrected, bounded):** R1.E3 exploratory + 1,200-step follow-up (700 run records); X001 E1–E6/E8 (234 records); R1.E4 infrastructure (36 tests, 0 runs).
- **Established negatively:** decoder-free learned routing underperforms matched GRU/weight-sharing on parity/carry8; SCRB parity edge does not reproduce; private modules compose at chance without alignment.
- **Established positively (bounded):** encoder removal is a useful attribution device; linear 16-anchor alignment recovers `perm32` composition (snap-on); discrete+codebook-snap is stable in-process to L128.
- **Blocked:** everything forward — no R1.E4 training loop, route-token bug, checkpoint RNG gap, no byte-only X001 channel.

## Phases

**Phase 1 — Unblock (Experiment A).** R1.E4 executable pipeline: fix deterministic route semantics, persist data-generator RNG in checkpoints, reconcile Stage-B task set, freeze Stage-C config. Exit criteria: end-to-end train→eval→checkpoint→resume→eval on a clean machine with identical results.

**Phase 2 — Screening (Experiment B).** Small paired runs (seeds 0,1,2; width 16; 400 steps) in corrected R1.E4: learned soft-soft vs corrected fixed vs deterministic-token-fixed vs random vs tied1/tied2 vs param-matched GRU on `perm_s3`, `registers2`, `routing`. Pre-register 5 pp minimum effect, ±5% params, ±10% MACs. Decision gate per frozen rule before any larger grid.

**Phase 3 — Genuine communication (Experiments C+D).** X002 byte-only channel (serialize→deserialize into a fresh object; exhaustive 32-state × ops transition validation); correct same-convention replacement (codecs stay with receiver, donor trained under shared codebook); genuine different-permutation control. Exit: replacement deltas at L1–L128 vs orig. H5 thresholds; discrete-vs-continuous under byte-only transfer (Experiment E).

**Phase 4 — Generalization (Experiment F).** Held-out widths/graphs/programs with R1.E4 reference solvers and held-out split discipline. Only after Phases 1–3 pass; finite-state memorization results do not license generalization claims.

**Phase 5 — Optional strengthening (only if Phases 1–4 warrant):** SCRB-ACT tuning, RIM-inspired variants, X001 E7 coordination experiment, 6,000-step R1.E3 replication at frozen budget. Each needs its own frozen protocol; none is required for the negative-result manuscript.

## Claim discipline at every phase

No novelty/efficiency/benchmark-superiority claims without matched measurement (params **and** MACs/latency/memory); distinguish dense routing training cost from sparse inference; preserve negative results; original hypothesis IDs only (HYPOTHESIS-REGISTRY.md).
