# models/aether-micro-004/scripts — M004 drivers

Purpose: end-to-end drivers for benchmarking, continued training,
evaluation, checkpoint selection, and owner packaging. All read the frozen
`../config.json`; none may redefine protocol constants.

## Key files

- `benchmark_m004.py` — throughput benchmark used to freeze the wall-clock
  cap before training (see `../config.json` training budget).
- `fetch_data_m004.py` — downloads/caches the licensed corpus and writes
  `../data/manifest.json` (Gutenberg public domain + Simple English
  Wikipedia CC BY-SA 4.0; document-disjoint train/validation/test splits
  frozen pre-training).
- `train_continue_m004.py` — continuation trainer: loads a verified M003
  parent, applies the documented fresh optimizer + cosine LR schedule,
  enforces the R0 cap (4882 steps × 4096 = 19,996,672 actual continued bytes
  per trajectory), flushes per-step JSONL, writes milestone training +
  inference checkpoints with `metadata.continued_bytes`, and a run
  `summary.json` with hashes/provenance.
- `evaluate_m004.py` — unified evaluator. `--mode selection` uses seeds
  9,000,001+ and a validation context sweep; `--mode test` uses seeds
  8,000,001+ and a test sweep. Fixed-length retrieval (historical
  comparability) + free-length (EOA termination, no true length given) +
  counterfactual both-answer accuracy + language BPB/accuracy +
  repetition/UTF-8/inference-speed. Writes `<run>.json` + `<run>.raw.json`.
- `select_m004.py` — ranks continuation milestones (+5M/+10M/+20M actual
  bytes) from selection-mode records only, by the frozen lexicographic
  rule (in-distribution fixed exact -> unseen-formatting fixed exact ->
  free terminated+exact -> validation BPB), writes `../results/selection.json`.
- `package_m004.py` — builds the private owner package in `../package-out/`
  (weights, `models.py`, `aether_infer.py`, `model_config.json`,
  `MODEL_CARD.md`, `README.md`, `SHA256SUMS`). Never publishes weights.

## Make / test changes

Run drivers from the repo root, e.g. `py -3 models/aether-micro-004/scripts/evaluate_m004.py
--weights <repo-relative .weights.pt> --mode selection`. Use `--max-items`
for smoke checks only; confirmatory records use the full frozen counts.
Never run `--mode test` for checkpoint selection.
