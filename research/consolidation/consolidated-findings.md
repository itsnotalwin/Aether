# Consolidated Findings — Cross-Track Synthesis

## Overarching Research Question

Can neural modules perform computation through a standardized latent interface, and what are the fundamental limits of independent module composition?

## Key Cross-Track Insights

### 1. Alignment is the Fundamental Bottleneck

Both tracks converge on the same finding: **alignment between independently trained modules is the primary obstacle to composition**, not capacity or compute.

- **R1.E3:** Learned routing (PRRT) cannot reliably beat fixed routing (sign-MIXED) and loses to matched GRU on parity/carry8. Why is **not established** — representation incompatibility is one hypothesis among several (under-training at 1,200 steps, train/inference mismatch, hop confound). SCRB's exploratory parity edge did not reproduce on fresh seeds.
- **AETHER-X001:** Private modules (100% single-step accuracy) compose at chance (~3%) through a shared latent interface. Shared codebook (X3) works for short sequences but collapses at L≥64.

### 2. Weight Sharing > Learned Routing

Across both tracks, weight-shared or weight-tied architectures outperform learned routing:

- **R1.E3:** `tied` (3.7k params, 4.0 s) beats PRRT (14.7k params, 28.4 s) on parity (0.985 vs 0.657) at 1,200 steps. SCRB is bimodal (0.854) on fresh seeds — not the strongest architecture; `gru_matched` = 1.000.
- **AETHER-X001:** Shared codebook (X3) achieves 100% at L≤32; private codebooks (X2) compose at chance.

**Implication:** Alignment through shared parameters or shared codebooks is more effective than learned routing for composition.

### 3. Length Collapse is a Real Phenomenon

Both tracks observe that shared/aligned systems collapse at longer sequence lengths:

- **R1.E3:** SCRB parity exploratory 0.999 at L32 → follow-up 0.854 (bimodal); carry8 shows degradation for PRRT.
- **AETHER-X001:** Shared system 100% at L≤32 → 9% at L64 → 4% at L128. Per-hop snap correction restores 100% through L128.

**Implication:** Error accumulation in discrete/quantized representations is a fundamental challenge for modular composition.

### 4. Parameter Matching is Essential for Fair Comparison

Both tracks emphasize that comparing architectures with different parameter counts is misleading:

- **R1.E3:** PRRT (14.7k params) vs gru_matched (14.9k params) — PRRT loses on parity/carry8.
- **AETHER-X001:** All independent systems have ~3.3K params/module; joint8 has 34.4K total (4× the invocations).

### 5. Negative Results are Scientifically Valuable

Both tracks preserve and report negative results:

- **R1.E3:** Learned routing does NOT beat fixed routing (MIXED on all tasks). No full fault tolerance. No parameter-matched advantage.
- **AETHER-X001:** Private composition fails despite perfect modules. Header-only 100% is an artifact. Wrong_perm replacement collapses at L≥4.

### 6. The Encoder-Free Design is Mechanically Sound but Limited

Removing the shared encoder (R1.E3) makes evaluation cleaner but reveals that:
- Modules can learn state transitions (parity, state, recall at 1.000)
- But composition requires alignment that learned routing alone doesn't provide
- Weight sharing (SCRB, tied) is a simpler and more effective solution for the tested tasks

## Cross-Track Comparison Table

| Dimension | R1.E3 | R1.E4 | AETHER-X001 |
|---|---|---|---|
| Architecture | PRRT + SCRB + baselines | Corrected PRRT/SCRB variants | Independent modules + shared codebook |
| Composition mechanism | Learned router selects module | Corrected routing + STE | Shared latent interface |
| Key positive result | PRRT compose +0.277 (task confounded); tied/gru_matched parity ≈1.0 | (no training runs) | Shared 100% at L≤32 (snap-on) |
| Key negative result | PRRT loses to gru_matched | (no training runs) | Private at chance for L≥4 |
| Alignment approach | Learned routing | Corrected learned routing | Shared codebook / adapters |
| Failure mode | Under-training at 800 steps | N/A | Length collapse at L≥64 |
| Parameters | 3.7k–15.3k | N/A | ~3.3K/module |

## Open Questions (Cross-Track)

1. **Why is SCRB bimodal on fresh seeds?** `[1,1,0.52,1,1,1,1,0.50,1,0.52]` — seed luck, halting pathology, or ACT instability?
2. **Can learned routing ever beat alignment?** R1.E3 says no at 1,200 steps except confounded compose; AETHER-X001 says alignment is the bottleneck. Cause of PRRT failure unisolated.
3. **What causes the length collapse?** Both tracks observe it; AETHER-X001 partially explains it (drift + codebook quantization).
4. **Is 16 anchors a universal constant for frame alignment?** AETHER-X001 says it works for d=16; depends on dimensionality and task.
5. **Can adapters generalize to unseen compositions?** AETHER-X001 shows 100% at L=1 but no long-length replacement data.
6. **What is the minimum budget for reliable composition?** R1.E3 shows 800 steps under-trains; AETHER-X001 uses 2000 steps per module.
7. **Does E7 (self-organizing interface) change conclusions?** Not executed in AETHER-X001.

## Recommended Next Steps

1. **R1.E4 Stage C screening** — Execute paired three-seed screening across perm_s3, registers2, routing, carry_chain, graph_walk at width 16, 400 steps.
2. **AETHER-X001 E7 execution** — If compute cap allows, run self-organizing interface experiment.
3. **Cross-track replication** — Test AETHER-X001's shared codebook approach on R1.E4's corrected task suite.
4. **Length collapse investigation** — Both tracks should jointly investigate the mechanism (drift, quantization, codebook saturation).
5. **6000-step replication at frozen budget** — R1.E3 plan specified this; not yet executed. Prerequisite: NEXT-EXPERIMENTS.md A (R1.E4 pipeline + defect fixes).