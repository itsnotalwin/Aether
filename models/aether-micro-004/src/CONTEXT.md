# models/aether-micro-004/src — M004 model, data, and metrics code

Purpose: the unchanged 333,312-parameter AETHER-Hybrid architecture, frozen
M003 procedural generators, the condition-C curriculum, byte utilities and
checkpoint I/O. No file here changes the M003 architecture.

## Key files

- `models.py` — `AetherMicro` hybrid (conv dilations 1,2,4 + causal
  attention), tied byte head, `build_model`, param count. Verbatim M003.
- `common_m004.py` — `load_config`, `model_config_dict`, `lr_at_step`
  (cosine continuation + 5% warmup), `eval_bpb`,
  `generate_greedy`/`generate_free` (fixed 128-byte frames), `sha256_file`,
  split byte assembly (`split_corpus_bytes`), seed derivations
  (`natural_seed`, `mixture_seed`, `procedural_seed`).
- `procedural_m003_frozen.py` — frozen M003 templates/generators
  (`kv_compact`, `kv_bracket`, `kv_remember`, `kv_arrow`, `kv_verbose`,
  `copy_numbered`) and `materialize`/`plan_episode`.
- `procedural_m004.py` — condition C: 5-stage frozen curriculum
  (copying -> single KV -> competing -> +passage QA -> 3-pair long-distance),
  EOA insertion with byte-exact spans, eval split configs
  (`unseen_values`, `unseen_keys`, `unseen_formatting`, `distance`,
  `longer_answers`, `competing`, `combinations`, `combined_ood`),
  same-length counterfactual replacement.
- `mixed_source.py` — interleaves natural windows and procedural batches by
  the frozen procedural ratio with answer-position weights.
- `stream_data_m004.py` — bounded-memory natural-byte streaming with
  resumable cursors.
- `checkpoints_m004.py` — `save_training_checkpoint`/`load_training_checkpoint`
  (optimizer + stream cursor + RNG), `save_inference_weights`,
  `load_inference_weights`, `verify_hash`.
- `baselines.py` — n-gram / copy baselines for context.
- `text_quality.py` — repetition/UTF-8/verbatim diagnostics.
- `context_eval.py` — context-utilization sweep helpers.
- `audit.py` — root cause/audit helpers (adapted from M003).

## Interfaces

All checkpoint payloads are `weights_only=True`-loadable tensors/prims;
`arch` selects the builder in `models.py`. Byte 0x00 is reserved as the
trained EOA delimiter and must never appear in natural training bytes
(asserted in `common_m004.py`).

## Make / test changes

Pure functions: unit-test span arithmetic and curriculum stage boundaries
before touching generators; run `py -3 -m unittest discover -s tests -v`
from `models/aether-micro-004/`. Do not edit `procedural_m003_frozen.py`
(experiment comparability depends on it being byte-identical to M003).
