# M005 src/

Model, data, and checkpointing code (training/eval share this layer).

- `models.py` — frozen hybrid LM (byte-identical to M003; 333,312 params).
- `procedural_m003_frozen.py` — verbatim M003 procedural generator (A/C).
- `procedural_m005.py` — diversified B/D training families, EOA insertion,
  16-split eval generator (`generate_eval_items_m005`), resumable batch
  sources (`make_procedural_source`). Held-out templates
  (`json_compact`, `table_pipe`, `dialogue_human`, `passage_where`) appear
  ONLY in evaluation, never in diversified training windows.
- `common_m005.py` — config/manifest loading, corpus bytes, `eval_bpb`,
  greedy/free generation, LR schedule (pure function of step), paths.
- `stream_data_m005.py` — bounded-memory `StreamingByteSource` with exact
  cursor resume; document resolution M005 raw -> M004 raw -> M003 -> M002.
- `mixed_source.py` — frozen-ratio (0.15) natural/procedural mixture with
  resumable state; `with_fresh_natural` preserves procedural RNG/counters.
- `checkpoints_m005.py` — atomic saves; training format
  `aether-m005-training-v1`, inference `aether-m005-inference-v1`
  (weights-only). Resume validates config-identity + arch.

Make/test changes: run the contract tests
(`py -3 -m unittest discover -s models/aether-micro-005/tests -v`); never
edit `models.py` / `procedural_m003_frozen.py` semantics post-freeze.
