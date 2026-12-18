# Model card — AETHER-M001 (M0 GRU baseline / M1 AETHER-Micro)

## Model details
- **M0**: 2-layer GRU byte-level LM, d=128, untied head. 263,936 params.
- **M1**: modular residual LM (2 pre-LN blocks; fixed uniform-mean modules: FFN/FFN/identity then FFN/causal-conv/identity), tied byte embedding/head. 150,400 params.
- Trained from scratch (no pretrained weights) on public-domain text, ~1M processed bytes, AdamW cosine, context 128. Seeds 0–2 each; this card describes seed 0 checkpoints (`m0_seed0`, `m1_seed0`) with seed variation reported in `report/EVALUATION.md`.
- Checkpoint sizes: M0 3,189,053 B; M1 1,838,685 B. SHA-256 in `results/checkpoint-hashes.json`.

## Intended use
Research prototype: load with `py -3 src/infer.py --checkpoint <path> --prompt "..."` and generate text offline to inspect what a ~1M-byte byte-level budget learns. Not intended for production text generation, chat, or any quality-sensitive use. Generation quality is poor by design of the budget (see Limitations) — outputs are fragments and loops, useful only as an engineering/learning diagnostic.

## Training data
8 Project Gutenberg texts (public-domain-derived, Project Gutenberg License), document-level disjoint splits: train 5 books (2.29 MB), validation 2 books (1.91 MB), test 1 book (0.42 MB, Frankenstein). Bodies extracted, byte-level, no case folding. Per-file hashes and URLs in `data/manifest.json`. No private/personal data.

## Evaluation
Bits-per-byte on held-out validation/test (details: `report/EVALUATION.md`):
- M0: val 4.04 BPB, test 3.96 BPB (seed 0). Unigram test 4.47, bigram test 3.54.
- M1: val 3.09 BPB, test 3.22 BPB (seed 0).
Metric = mean negative log-likelihood per byte / ln 2 over seeded windows of the full split; next-byte accuracy also reported (M1 0.385 val vs M0 0.246).

## Limitations
- Tiny budget (244 steps): both models produce incoherent text; greedy decoding falls into repetition loops. Do not judge the architectures by prose quality at this scale, and do not deploy these weights.
- M1 receptive field is 9 bytes (no attention/recurrence); M0 can in principle use long context but has not learned to at this budget.
- Parameter counts differ (M1 = 57% of M0); no efficiency/superiority generalization beyond this protocol is claimed.
- Single machine CPU measurements; inference throughput numbers are Python-loop-bound wall clocks.

## Provenance & release status
Weights are **local owner artifacts**. They are gitignored and must not be published without owner approval (AETHER rules). After the first model commit, seed-0 `best.pt` files are available locally under `results/runs/m0_seed0/` and `results/runs/m1_seed0/`; hashes allow integrity checking. Code (`src/`), config, data manifest, metrics evidence, and reports are committed on branch `research/aether-micro-001`.
