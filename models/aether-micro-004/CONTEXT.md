# models/aether-micro-004 — Continued Learning (M004)

Purpose: continue the verified M003 333,312-parameter AETHER-Hybrid (2 parent
seeds × 3 conditions A natural / B original-mix / C improved-curriculum,
20M nominal continued bytes each = 120M R0 total) and deliver an improved,
runnable model. Architecture unchanged from M003; EOA byte 0x00 is the
trained end-of-answer delimiter (condition C only).

## Key files

- `config.json` — frozen protocol: parents, optimizer/LR continuation,
  budgets, milestones (steps 244/1220/2441/4882 = 999424/4997120/9998336/
  19996672 actual continued bytes at batch 4096), data splits/licenses,
  eval seeds, selection rule, success criteria. Do not edit after training
  starts.
- `PROTOCOL.md` — pre-registration (hypotheses, conditions, eval design,
  budget, success criteria, reporting rules).
- `ARCHITECTURE.md` — what changed vs M003 (data, curriculum, EOA) and
  what did not (333,312-param hybrid).
- `src/models.py` — architecture (verbatim M003, 333,312 params).
- `src/common_m004.py` — byte utilities, splits, LR schedule, BPB eval
  (generators live here too). Checkpoint I/O is in `src/checkpoints_m004.py`.
- `src/procedural_m003_frozen.py` — M003 generators/templates (frozen).
- `src/procedural_m004.py` — condition C curriculum (5 stages), EOA spans,
  eval split configs, counterfactuals.
- `src/mixed_source.py`, `src/stream_data_m004.py` — batch mixing/streaming.
- `src/checkpoints_m004.py` — training/inference checkpoint save/load.
- `src/baselines.py`, `src/text_quality.py`, `src/context_eval.py`,
  `src/audit.py` — frozen-reference metrics (adapted from M003).
- `scripts/train_continue_m004.py` — continuation trainer (R0 cap,
  per-step JSONL + milestone checkpoints incl. `continued_bytes`).
- `scripts/evaluate_m004.py` — unified evaluator (`--mode selection|test`;
  selection seeds 9,000,001+ / test seeds 8,000,001+; fixed 128-byte
  frames; fixed-length + free-length + counterfactual; validation sweep
  for selection evidence, test sweep for final evidence). Output files are
  named `<run>__<weights-stem>.json` (+ `.raw.json`) so milestones of one
  run never overwrite each other.
- `scripts/select_m004.py` — frozen lexicographic selection on
  selection-mode records only -> `results/selection.json`.
- `scripts/package_m004.py` — owner package builder (`package-out/`,
  gitignored; trained weights stay private).
- `package/aether_infer.py` — offline inference CLI (continue/qa modes,
  copied verbatim into the package).
- `data/manifest.json` — provenance/licensing for every document.
- `report/` — M004 report (written at close-out).
- `results/` — training logs (`runs/`, gitignored), eval records
  (`evals/`), `selection.json`, compute logs.

## Dependencies / interfaces

Requires Python 3.10+ and PyTorch (CPU sufficient). Parent weights come
from `models/aether-micro-003/` (verified SHA-256 in `config.json`); M003
sources are never modified. Checkpoint format is `weights_only=True`-safe
(no pickled custom objects): `{format, arch, model_config, state_dict,
run_identity, config_identity_sha256, metadata}`.

## Make / test changes

    py -3 -m unittest discover -s tests -v            # contract tests
    py -3 scripts/benchmark_m004.py                   # throughput benchmark
    py -3 scripts/train_continue_m004.py --condition A --parent-seed 0 --max-steps 5
    py -3 scripts/evaluate_m004.py --weights <path> --mode selection
    py -3 scripts/select_m004.py
    py -3 scripts/package_m004.py

Never mix selection and final-test seeds; never select on test evidence.
Trained `.pt` weights and `package-out/` are owner-private (gitignored)
unless the owner explicitly approves publication. See `../CONTEXT.md`
and `PROTOCOL.md` for the full evidence rules.
