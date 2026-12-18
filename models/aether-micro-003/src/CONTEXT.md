# src — CONTEXT

- models.py — hybrid/conv/transformer byte LMs, exact parameter/MAC/reach
  reporting.
- procedural.py — deterministic procedural retrieval data (windows, eval items,
  weighted batch source). Data only; no model-time retrieval.
- mixed_source.py — frozen-ratio natural/procedural batch mixture with exact
  resume and separate byte accounting.
- stream_data.py — incremental streaming loader, frozen M003 splits, portable
  document-path resolution, Gutenberg normalization.
- checkpoints.py — atomic training checkpoints (trusted-local) and weights-only
  inference exports carrying run identity + config hash.
- train.py — CLI trainer: condition A/B, weighted procedural answer loss,
  milestone checkpoints, exact resume, held-out validation.
- benchmark.py — throughput benchmark that froze the compute budget.
- run_matrix.py — pilot/main driver with identity-validated skipping.
- retrieval_eval.py — autoregressive exact-copy/per-byte accuracy (primary) and
  teacher-forced diagnostics (secondary).
- context_eval.py — fixed-target context sweep, corrected repeat probe,
  earlier-context counterfactual.
- text_quality.py — strict UTF-8 validity, repetition stats, path scrubbing.
- audit.py — canonical identity hashing and run/manifest validation.
- evaluate.py — formal per-checkpoint evaluation with identity-checked reuse.
- infer.py — offline inference CLI.
- baselines.py — unigram/bigram/trigram/interpolated n-gram controls
  (memory-bounded evaluation).
- fetch_manifest.py — one-time corpus fetch + provenance/integrity manifest.

No module calls an external LLM, performs retrieval-based answer substitution,
or writes outside the repository except the documented read-only corpus fetch.
