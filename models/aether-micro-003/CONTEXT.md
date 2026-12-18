# models/aether-micro-003 — CONTEXT

AETHER-M003: learned memory, attention and language development. Branch
research/aether-micro-003, base commit 8197852d5c081b214e96cd357378bce917112ac4
(verified AETHER-M002). CPU-only, strict R0, no pretrained weights, no external
inference APIs, no retrieval at model runtime.

## Key files

- config.json — frozen protocol: architectures, parameter counts, data
  provenance/hashes, procedural-data config, budgets, evaluation spec, and the
  proposed continuation criteria frozen before substantive training.
- ARCHITECTURE.md — AETHER-Hybrid and matched controls, exact parameter and MAC
  accounting, receptive-field corrections.
- PROTOCOL.md — run matrix, compute budget, generalization integrity, and the
  M002 evaluation defects corrected here.
- src/models.py — Hybrid / serial-conv / Transformer byte LMs.
- src/procedural.py — procedural retrieval data generator (data only).
- src/mixed_source.py — frozen-ratio mixture with exact resume/accounting.
- src/stream_data.py — incremental streaming loader + frozen M003 splits
  (fresh test documents; M002 test books treated as historical evidence).
- src/train.py — trajectory trainer with 1M/5M/10M checkpoints and exact resume.
- src/checkpoints.py — atomic training checkpoints and weights-only inference
  exports carrying seed/budget/step/condition/config identity.
- src/retrieval_eval.py — genuine autoregressive copy/retrieval evaluation
  (teacher-forced loss kept only as a diagnostic).
- src/context_eval.py — fixed-target context sweep, corrected repeat probe,
  earlier-context counterfactual.
- src/text_quality.py, src/audit.py — strict UTF-8 validity and run-identity
  validation (M002 defect fixes).
- src/evaluate.py — formal per-checkpoint evaluation and identity-checked
  result reuse.
- src/infer.py — offline inference CLI (--info, prompt, interactive).
- src/select_model.py — validation-evidence-only checkpoint selection.
- src/export_package.py — portable selected-model package + SHA-256 manifest.
- src/benchmark.py, src/run_matrix.py — frozen throughput benchmark and
  pilot/main matrix driver.
- tests/ — 54 regression tests (architectures, causality/reach, generator
  integrity, streaming, checkpoints/resume, evaluation corrections, inference).
- results/ — frozen benchmark, run logs/summaries, evaluation JSON, checkpoint
  hashes, model package manifest. Large .pt weights are local and gitignored
  (owner approval required before publication).
- report/EVALUATION.md, MODEL-CARD.md, HANDOFF.md, LIMITATIONS.md — evidence,
  packaging, limitations.

## How to run

    py -3 -m unittest discover -s tests -v
    py -3 src/benchmark.py
    py -3 src/run_matrix.py --phase pilot
    py -3 src/run_matrix.py --phase main
    py -3 src/evaluate.py --runs results/runs/main_* --out results/evaluation.json
    py -3 src/infer.py --checkpoint results/runs/main_hybrid_mixed_seed0/best.weights.pt --prompt "Alice was beginning" --temperature 0.8 --top-k 40

Windows: use py -3. Training streams incrementally from the local cache
(--prefer-cache) or live HTTPS; no paid APIs.

## Dependencies / interfaces

PyTorch CPU, NumPy, Python standard library. All architectures implement
forward(ids[B,T]) -> logits[B,T,256]; position t predicts byte t+1. Training
checkpoints are trusted-local pickle; *.weights.pt exports load with
weights_only=True and include the full run identity.
