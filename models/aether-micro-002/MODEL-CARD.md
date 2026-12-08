# Model card — AETHER-M002 (micro2, conv_pm, gru_pm, transformer_pm)

## Overview

Four byte-level autoregressive language models trained from scratch on public-domain
(Project Gutenberg) text under one frozen protocol (`config.json`, 2026-12-08), branching from
AETHER-M001 (`a8c62f2…`). No pretrained weights, no external APIs, no retrieval-based generation.
The candidate is **micro2**: a fixed-composition modular residual network (uniform average of
FFN / dilated depthwise causal conv / identity per block, dilations 1–128→32, tied byte embedding
and head, 334,848 parameters, theoretical receptive field 127 positions). Controls at matched
parameters: **conv_pm** (serial dilated conv, 336,384), **gru_pm** (1-layer GRU, 335,156),
**transformer_pm** (2-layer causal Transformer, 335,040). Historical M001 architectures
(micro1, gru1) were retrained fresh to 1M bytes for reference.

## Training data (provenance)

13 Project Gutenberg texts (public domain in the US; per-document URLs/SHA-256/byte counts in
`data/manifest.json`). Document-disjoint splits: train 9 texts, validation 2 (Dracula, Great
Expectations; selection only), **test 2 fresh texts (Moby-Dick, The Odyssey)** never used in M001.
Exact-duplicate and cross-split near-duplicate screening: none found. Training windows are drawn
from a bounded-memory stream (512-window shuffle reservoir, seeded document order) and never cross
document boundaries; the stream cursor is part of every training checkpoint. Processed budgets:
1M / 5M / 10M bytes per trajectory (≈2.4 epochs over the ~4.2M-byte train union at 10M).
Vocabulary: raw UTF-8 bytes (ids 0–255), no special tokens. No private user data.

## Intended use / limitations

Research prototype for studying context use and modular composition in tiny byte LMs — **not** a
general-purpose text generator. At 10M processed bytes:

- Held-out test BPB: conv_pm 2.534±0.016, micro2 2.580±0.014, transformer_pm 2.627±0.016,
  gru_pm 2.749±0.017 (vs interpolated n-gram 3.149, trigram 3.022).
- Learned context use beyond ~16 bytes is minimal for the conv family (context sweep flat within
  ~0.005 bits from L9→L128); the Transformer shows a small real gain (~0.03–0.04 bits). All models
  fail the synthetic ~100-byte copy probe (0% exact copies). Treat long-context competence as
  **unproven** for micro2/conv_pm at this budget.
- Greedy decoding loops severely (repeated-trigram rate 0.71–0.99); sampled text at T=0.8 is
  word-like but semantically incoherent. No decoding filters are applied in the CLI by default
  beyond optional temperature/top-k.
- Parameter matching (±0.5%) is not compute matching; inference speed varies ~6× across models.

## Artifacts & reproducibility

- Weights-only inference exports (`*.weights.pt`, loadable with `weights_only=True`) and full
  training checkpoints (model+optimizer+RNG+stream cursor+schedule+provenance+best-val) are stored
  locally under `results/runs/<arch>_seed<n>/` and are **gitignored — not published** without
  owner approval. SHA-256 hashes: `results/checkpoint-hashes.json` (168 files hashed).
- Fresh-process deterministic generation verified for micro2 (greedy and seeded sampling
  reproduce byte-identical continuations; stdout-only comparison).
- Offline inference: `py -3 src/infer.py --checkpoint results/runs/micro2_seed0/best.weights.pt --prompt "..." --temperature 0.8 --top-k 40` (also `--info`, `--greedy`, `--stream`, `--interactive`).

## Ethical / safety notes

Trained only on public-domain books; generations from learned weights only. Output quality is
poor and unreliable — outputs must not be presented as factual. No personal data in training set.
