# AETHER-M002 — evaluation report

Branch `research/aether-micro-002`, base `a8c62f29e3ffeee2a13e6c8671c4f80e715001b5` (AETHER-M001).
Protocol frozen in `config.json` (2026-12-08) before confirmatory training. CPU-only, strict R0
(no paid data/APIs/compute), no pretrained weights, no router/PRRT.

## Protocol

- Continuous trajectories evaluated at 1M / 5M / 10M processed training bytes (one uninterrupted
  run per seed; milestone weights saved inside the trajectory).
- Primary matrix (to 10M): `micro2` (candidate), `conv_pm`, `gru_pm`, `transformer_pm` × seeds 0–2.
  Parameter matching vs micro2 (334,848): conv_pm 336,384 (+0.46%), gru_pm 335,156 (+0.09%),
  transformer_pm 335,040 (+0.06%) — all within ±0.5%, well inside the ±5% requirement.
- Historical controls (fresh streamed runs to 1M): `micro1` (150,400), `gru1` (263,936) × seeds 0–2.
- Data: 13 Project Gutenberg (public-domain) texts. Train 9 docs (~4.2M body bytes; 10M processed
  bytes ≈ 2.4 epochs over the union stream). Validation (selection only): Dracula + Great
  Expectations. **Fresh test**: Moby-Dick + The Odyssey — never used in M001; M001's Frankenstein
  test is retained only as historical evidence. All splits document-disjoint; exact-duplicate and
  cross-split near-duplicate (2KB-block Jaccard ≥ 0.5) checks: none found (`data/manifest.json`).
- Streaming: bounded-memory incremental reads (HTTP or cache files) through a 512-window shuffle
  reservoir; windows never cross document boundaries; stream cursor checkpointed for exact resume.
  Streaming extraction was verified byte-identical to the cached-body reference on all 13 documents
  (a normalization bug in the first streaming draft — CRLF/run handling — was caught by this check
  and fixed before any confirmatory run; see HANDOFF).
- Baselines fit on train only: unigram / bigram / trigram / interpolated n-gram.
- "Best" below = validation-selected checkpoint (best.val_bits_per_byte across the trajectory's
  periodic evaluations); milestones are the weights at exactly 1M/5M processed bytes.

## Held-out results (bits per byte, mean ± sd over seeds 0–2)

| model | params | 1M val | 1M test | 5M val | 5M test | best val | best test |
|---|---:|---:|---:|---:|---:|---:|---:|
| micro2 (candidate) | 334,848 | 2.942±0.193 | 3.072±0.049 | 2.556±0.028 | 2.660±0.041 | 2.174±0.021 | **2.580±0.014** |
| conv_pm (serial conv) | 336,384 | 2.800±0.178 | 2.964±0.058 | 2.528±0.025 | 2.636±0.036 | 2.127±0.024 | **2.534±0.016** |
| gru_pm (1-layer GRU) | 335,156 | 3.326±0.232 | 3.392±0.063 | 2.767±0.020 | 2.803±0.016 | 2.375±0.024 | 2.749±0.017 |
| transformer_pm | 335,040 | 3.402±0.238 | 3.502±0.029 | 2.671±0.033 | 2.741±0.035 | 2.216±0.019 | 2.627±0.016 |
| micro1 (hist., 1M only) | 150,400 | — | — | — | — | 3.297±0.176 | 3.387±0.037 |
| gru1 (hist., 1M only) | 263,936 | — | — | — | — | 4.235±0.151 | 4.101±0.026 |

Statistical baselines (test): unigram 4.552, bigram 3.569, trigram 3.022, interpolated 3.149 BPB.

Next-byte accuracy (best, test): micro2 0.498±0.001, conv_pm 0.508±0.002, gru_pm 0.468±0.002,
transformer_pm 0.483±0.002, micro1 0.342±0.003, gru1 0.240±0.015.

## What the numbers say (and do not say)

1. **M002 ≫ M001 at equal protocol.** At 10M processed bytes the primary models reach 2.53–2.75
   test BPB vs micro1's 3.39 and gru1's 4.10 at 1M under the same fresh splits/streaming. The 1M
   milestones already improve on M001 heads (micro2 3.072, conv_pm 2.964 test vs micro1 3.387).
   This improvement is jointly attributable to the larger budget, longer effective context, fresh
   train pool, and architecture — it is **not** evidence for any single factor.
2. **Modularity does not beat its serial control.** conv_pm (same dilations/receptive field,
   serial FFN+conv blocks) is consistently slightly better than micro2: test BPB 2.534 vs 2.580,
   winning all three paired seeds at 10M and at the 1M milestone; at 5M the gap is 2.636 vs 2.660.
   Under this protocol there is **no evidence that the uniform-average modular composition helps**;
   the honest conclusion is that dilation + tied embeddings + residual/normalization carry the
   gain, and the serial control captures slightly more of it. micro2 retains its structural
   motivation (independently replaceable slots) — untested as a replacement benefit here.
3. **Parameter-matched conventional models are strong.** The 1-layer GRU (335k) and small
   Transformer (335k) both beat the interpolated n-gram (3.149) comfortably at 10M; the dilated-conv
   family (micro2/conv_pm) beats both by ~0.1–0.2 BPB on test. No architecture dominates on every
   axis: transformer_pm is fastest at inference (~514 B/s single-sequence greedy vs micro2 ~221,
   conv_pm ~236, gru_pm ~146, micro1 ~753, gru1 ~82 B/s on this machine).
4. **Compute ≠ parameters.** micro2 and conv_pm have identical dense-parameter MAC accounting
   (~327,680 MACs/predicted byte) yet different wall-clock (450/368/441s vs 482/363/445s per 10M
   run — comparable). GRU wall-clock is lowest (337/387/323s) despite sequential recurrence;
   all throughput figures are single-machine CPU measurements including Python overhead.

## Context utilization (the honest negative result)

Fixed-target sweeps on the fresh test split (identical targets at every limit; best checkpoints):

| model | L9 | L16 | L32 | L64 | L128 |
|---|---:|---:|---:|---:|---:|
| micro2 (seeds) | 2.647–2.688 | 2.643–2.681 | 2.645–2.679 | 2.645–2.676 | 2.644–2.663 |
| conv_pm | 2.593–2.638 | 2.588–2.632 | 2.588–2.628 | 2.589–2.629 | 2.589–2.628 |
| transformer_pm | 2.760–2.785 | 2.750–2.782 | 2.737–2.775 | 2.715–2.739 | 2.730–2.754 |
| micro1 | 3.431–3.520 | = | = | = | = (flat by construction) |

- Theoretical receptive field (micro2/conv_pm = 127 positions) is **not** the same as learned use:
  for the conv family, BPB at L9 is within ~0.005 bits of L128. The repeat probe (targets whose
  last 8 bytes occurred earlier within 128B) gives gains of only +0.004…+0.024 bits for micro2 and
  +0.008 for conv_pm going from 9→128 bytes of context. The Transformer shows a small but real
  long-context signal (L128 vs L9 ≈ 0.03–0.04 bits; repeat gains +0.034…+0.059).
- Synthetic copy probe (12-byte code repeated after ~86 bytes of random filler): **all models score
  ~12–13 BPB (≈1% next-byte accuracy, 0% exact copies) — i.e. no model learned to retrieve the code.**
  Diagnosed per-position: predictions are generic filler continuations; nothing in training
  teaches cue-triggered verbatim recall at this scale/budget. Reported as-is; the probe is a
  capability ceiling check, not a train/eval mismatch (fixture verified structurally in tests).
- Conclusion: at 10M processed bytes on ~4.2M unique train bytes, the models are effectively
  **local-statistics learners with a small long-context bonus (Transformer)**. Effective context
  utilization beyond ~16 bytes is minimal for every architecture here. This is the main open
  problem for M003: either train longer, add explicit copy/induction pressure, or both.

## Language quality

- All generations preserved verbatim in `results/evaluation.json` and `EXAMPLE-GENERATIONS.md`
  (no decoding filters applied; greedy + T=0.8 sampled).
- Sampled text is markedly more word-like than M001 (unique-word ratio ~0.75–0.88 vs M001's
  fragments) but still semantically incoherent ("…he saw how rushed not you can of superable…").
- Greedy decoding collapses into loops for every architecture (repeated-trigram rate 0.71–0.99;
  micro2 seed0: " the street of the street of the street…"). M002 models repeat less than M001
  (micro1 greedy rep3 ≈ 0.97) but greedy remains unusable. Sampled repetition is ~0 by the
  trigram metric; quality limits are semantic, not just looping.
- Selection note: "best" checkpoints are validation-selected per trajectory, so best-test numbers
  carry mild selection bias; milestone numbers (1M/5M, no selection) are the unbiased trajectory
  evidence and show the same ordering.

## Resources (this machine, CPU)

- Training wall-clock per 10M-byte run: gru_pm 323–387s, transformer_pm 310–314s, micro2 368–451s,
  conv_pm 363–482s. Historical 1M runs: micro1 14–22s, gru1 37–40s.
- Inference (single-sequence greedy, incl. Python loop): micro1 ~753 B/s, transformer_pm ~514,
  conv_pm ~236, micro2 ~221, gru_pm ~146, gru1 ~82 B/s.
- Weights-only checkpoint sizes: ~1.34–1.37 MB (335k models), 0.61 MB (micro1), 1.06 MB (gru1).
- Peak memory: not instrumented beyond tracemalloc-free forward passes; streaming keeps resident
  data bounded (one document chunk + reservoir + one batch by construction).

## Limitations

- Single-machine CPU timings; ±5% parameter matching is not compute matching (see above).
- Test = 2 books; validation doubles as selection set (best-checkpoint bias noted).
- Copy/repeat probes are small (n=1024 targets / 64 items) fixtures.
- No hyperparameter tuning budget was spent per architecture (shared LR/schedule) — rankings could
  shift under per-arch tuning; claims are limited to this frozen protocol.
