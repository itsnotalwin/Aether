# models/aether-micro-002 — CONTEXT

AETHER-M002: longer-context byte-level language models, matched controls, genuine bounded-memory streaming data, reliable checkpoints, and context-utilization evaluation. Branch `research/aether-micro-002`, base commit `a8c62f29e3ffeee2a13e6c8671c4f80e715001b5` (AETHER-M001).

## Key files

- `config.json` — frozen comparison configuration, created after throughput benchmarking and before confirmatory training.
- `ARCHITECTURE.md` — M002 candidate/control specifications, exact parameter accounting, receptive-field derivation, and compute distinctions.
- `src/models.py` — dilated modular AETHER-Micro-002, parameter-near-matched GRU, plain causal-conv control, and small causal Transformer.
- `src/stream_data.py` — bounded-memory HTTP/document streaming, deterministic order, bounded shuffle reservoir, document-boundary-safe windows, stream cursor, and offline fixtures.
- `src/cached_data.py` — M001-style cached corpus control retained for reproducibility comparisons.
- `src/checkpoints.py` — atomic full training checkpoints (model/optimizer/RNG/cursor/schedule/provenance/best) and separate weights-only inference exports. Training checkpoints remain trusted-local pickle; inference exports load with `weights_only=True`.
- `src/train.py` — continuous trajectory trainer evaluated at frozen byte milestones; exact resume validation and non-finite rejection.
- `src/infer.py` — offline inference CLI with temperature/top-k, streaming output, metadata/throughput, both full checkpoints and weights-only exports.
- `src/context_eval.py` — fixed-target context-limit scoring and held-out retrieval/copying probes.
- `src/baselines.py` — unigram, bigram, trigram, and interpolated/perplexity-smoothed n-gram controls.
- `src/evaluate.py` — formal held-out/language-quality/resource/generation evaluation.
- `tests/` — architecture, causality/receptive-field, streaming cursor, checkpoint/resume, data-integrity, and inference tests.
- `results/` — frozen trajectories, raw/aggregate evaluation, generations, checkpoint hashes, and resource records. `.pt` weights are gitignored local artifacts.
- `report/EVALUATION.md`, `MODEL-CARD.md`, `HANDOFF.md` — evidence narrative, model card, and reproduction handoff.

## How to run

```sh
py -3 -m unittest discover -s tests -v
py -3 src/train.py --arch micro2 --seed 0 --out results/runs/micro2_seed0
py -3 src/infer.py --checkpoint results/runs/micro2_seed0/best.weights.pt --prompt "Alice was beginning" --temperature 0.8
```

Use `py -3` on this Windows machine. Training is CPU-only. The streaming path needs the documented public-domain source endpoints on first use; cached/fixture modes are offline.

## Dependencies / interfaces

PyTorch CPU, NumPy, and Python standard library only. All neural architectures use `forward(ids[B,T]) -> logits[B,T,256]`; position `t` predicts byte `t+1`. Full training checkpoints are trusted-local only. Inference-only exports contain tensors plus scalar/string metadata and are read with `weights_only=True`.
