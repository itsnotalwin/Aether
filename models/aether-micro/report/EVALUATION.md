# AETHER-M001 evaluation report

Frozen protocol: `config.json` (2026-12-08), branch `research/aether-micro-001`, base `13603cf0060ddbddb2d2aea25d509b3d68ab71ea`. Raw numbers: `results/evaluation.json`, `results/evidence/*.metrics.jsonl`, `results/checkpoint-hashes.json`. Trained `.pt` weights are local owner artifacts (gitignored, never to be published without owner approval); hashes committed.

## Setup

- Byte-level autoregressive LM, vocab 256 (bytes 0–255), context 128, next-byte cross-entropy, AdamW lr 0.003 cosine (5% warmup, floor 10%), grad clip 1.0, batch 32.
- Budget: 244 steps × 32 × 128 = 999,424 processed training bytes per run (target ~1M; no increase). Embedding init N(0, 0.02) both models (pre-training fix, documented in `ARCHITECTURE.md`).
- Data (Project Gutenberg, document-level disjoint, body-extracted): train = Alice, Pride and Prejudice, Sherlock Holmes, Treasure Island, Dorian Gray (2,294,644 B, sha256 `f8998c8bac82…`); validation = Dracula + Great Expectations (1,908,945 B, `a7a5865c8c81…`); test = Frankenstein (421,393 B, `cff56b5e85dc…`). Full hashes in `data/manifest.json` + `evaluation.json`. No document appears in two splits; no duplicates possible by construction.
- M0 (GRU, 2-layer, d=128): **263,936 params**. M1 (AETHER-Micro, 2 fixed-composition blocks, tied head): **150,400 params** (57% of M0 — structural, documented in `ARCHITECTURE.md`; no silent width-matching). Both in the 100k–500k target band.
- Seeds 0, 1, 2 for both architectures (paired). CPU-only, 4 torch threads, Python 3.12 / torch 2.15 CPU on this machine.
- Smoke first (100k bytes, seed 0): M0 val 4.64 BPB, M1 val 4.23 BPB — both finite, both beyond unigram. Proceeded to main runs.

## Results (bits per byte on held-out splits; lower is better)

| model | params | val BPB (seeds 0/1/2) | test BPB (seeds 0/1/2) | val acc (seed 0) | ckpt size |
|---|---:|---|---|---|---:|
| unigram (α=1) | — | 4.610 | 4.472 | 0.169 | — |
| bigram (α=0.1) | — | 3.461 | 3.536 | 0.295 | — |
| M0 GRU | 263,936 | 4.041 / 3.925 / 4.161 | 3.963 / 3.867 / 4.093 | 0.247 | 3,189,053 B |
| M1 AETHER-Micro | 150,400 | 3.093 / 3.065 / 3.086 | 3.219 / 3.192 / 3.212 | 0.385 | 1,838,685 B |

Means: M0 val 4.042 ± 0.096, test 3.974 ± 0.093. M1 val 3.081 ± 0.012, test 3.208 ± 0.011. Uniform-guess reference: 8.0 BPB. An independent re-check of seed-0 checkpoints with a different eval seed and 4× windows agreed within ±0.01 BPB (M1 test 3.210, M0 test 3.949), so the eval-window sampling is not driving the gap.

**Science continuation criteria (§8) — met for both architectures:** runs end-to-end; both learn far beyond unigram (test: M0 3.97 vs 4.47; M1 3.21 vs 4.47); finite held-out loss; generation from learned weights verified; save/load/resume verified (resume-equivalence unit test; fresh-process CLI reproduction exact for greedy and seeded sampling).

**Honest comparison:** at this budget M1 beats M0 on every seed, on validation and on the untouched test split, with 43% fewer parameters, smaller checkpoints (1.84 MB vs 3.19 MB), and faster measured inference (~764 vs ~86 bytes/s single-sequence greedy on this machine — Python-loop bound, reported as measured). M1 also beats the smoothed bigram on test (3.21 vs 3.54); M0 does **not** beat the bigram on validation (4.04 vs 3.46) and only edges unigram clearly — M0 is worse than the bigram on validation, which says more about the tiny budget (244 steps) than about GRUs.

## Limitations (stated plainly)

1. **Generation quality is poor for both.** Greedy decoding collapses into loops (" the the the the…") for both models on all four fixed prompts; temperature-0.8 sampling produces word-like fragments with no coherent grammar (verbatim samples preserved in `results/evaluation.json` and `EXAMPLE-GENERATIONS.md`). This is expected at ~1M bytes: the models have learned local byte statistics (enough to beat unigram/bigram by a wide margin) but have not learned to sustain text. No retrieval, no external model — gibberish comes from the learned weights themselves.
2. **M1's receptive field is 9 bytes** (causal conv kernel 9, position-wise FFNs, no attention/recurrence). Its win here is a local-statistics win. It has *not* been shown to use long context; M0's GRU state can in principle, but at 244 steps it has not learned to either. Any claim beyond "better local byte modelling at this budget" is unsupported. See `ARCHITECTURE.md` causality section.
3. **Parameter mismatch.** M1 has 57% of M0's parameters. The assignment asked for a close match "as practical"; closing the gap needs a width-matched M1 variant under a new frozen config, not done silently here. M1 winning with *fewer* parameters makes the direction of the confound conservative for the comparison, but it is still a confound for any efficiency claim — none is made.
4. **Single machine, wall-clock numbers** (training ~11–45 s/run depending on load; inference loop-bound). Peak memory is reported only as a tracemalloc forward-pass figure in `evaluation.json`, not as a rigorous RSS measurement.
5. **Test split is one book** (Frankenstein). Validation (2 books) was used for checkpoint selection (`best.pt`); test was evaluated once after freezing.

## What this establishes and what it does not

Established: a genuine first-generation AETHER LM prototype exists — two architectures train end-to-end from scratch on public-domain text, beat trivial baselines by a wide margin, save/load/resume, and generate offline from local weights via CLI. M1's fixed modular composition is not a liability at this scale; it is ahead of the conventional baseline with fewer parameters.

Not established: architectural superiority in general (one budget, one data mix, 3 seeds, mismatched parameter counts), long-context ability, module interchangeability, or any efficiency claim beyond the measured local numbers. Next steps per assignment §9 (frozen-backbone module training, width-matched config, longer budgets) require a new frozen config and owner approval — none were started here.

## Reproduction of the numbers

```sh
py -3 src/fetch_data.py
py -3 src/train.py --arch gru   --seed 0 --train-bytes 1000000 --out results/runs/m0_seed0
py -3 src/train.py --arch micro --seed 0 --train-bytes 1000000 --out results/runs/m1_seed0
py -3 src/evaluate.py --runs results/runs/m0_seed0 results/runs/m1_seed0 --out results/evaluation.json
py -3 -m unittest discover -s tests -v
```
