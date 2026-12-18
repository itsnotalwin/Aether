# src — CONTEXT

Model definition, data pipeline, training/evaluation CLIs for AETHER-M001.

- `models.py` — `build_model(arch, cfg)`, `GRULanguageModel`, `MicroLanguageModel`, `ModuleBlock` (fixed uniform-mean combining of FFN/conv/identity modules; no routing, no learned gating). Both expose `forward(x)->logits`.
- `data.py` — `load_split(name, data_dir)` returns concatenated split bytes (document-level, disjoint); `ByteWindowDataset` streams seeded random windows (context_len) from a memory window; `extract_gutenberg_body(bytes)->bytes` strips header/footer; `sha256_hex`. Bounded memory: datasets are held as bytes (≤ ~4 MB total) and batches are materialized per step only.
- `baselines.py` — `UnigramModel`, `BigramModel` with `log_loss_bits_per_byte(data)` / accuracy; fit on train split only.
- `train.py` — `--arch gru|micro --seed N --train-bytes B --out DIR [--resume CKPT] [--data-dir DIR] [--config PATH]`. Writes `metrics.jsonl`, `best.pt`, `last.pt`, `run.json`. Non-finite loss raises immediately. Deterministic given seed (torch threads pinned via `--threads`).
- `infer.py` — `--checkpoint PATH --prompt STR [--max-new N] [--temperature T] [--greedy] [--seed N] [--info]`. Loads checkpoint, generates autoregressively, prints continuation. `--info` prints arch/params/step without generating.
- `evaluate.py` — `--runs DIR... --out evaluation.json [--data-dir DIR]`. Fits baselines on train split, evaluates each run checkpoint on validation + test, times inference, dumps fixed-prompt generations (preserved verbatim, including poor ones).
- `fetch_data.py` — downloads the 8 frozen Gutenberg texts to `data/raw/`, writes `data/manifest.json` with SHA-256 + split assignment. One-time network use; training/eval/inference never touch network.

Run tests from `models/aether-micro/`: `py -3 -m unittest discover -s tests -v`.
