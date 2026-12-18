# AETHER-M005 — Generalization & Contextual Intelligence

Continued training of the frozen 333,312-parameter AETHER-Hybrid (128-byte
context) from both M004 condition-B parent checkpoints, in a controlled 2x2
factorial: format diversity (original vs diversified procedural training)
crossed with termination supervision (EOA delimiter vs none), across both
parent seeds = 8 trajectories x 5M additional processed bytes (40M total).
Protocol frozen before training in `PROTOCOL.md` / `config.json` /
`HYPOTHESES.md`. M004's issues are corrected in `M004_ADDENDUM.md` (addendum
written at M005 freeze; M004 evidence untouched).

Key files:
- `config.json` — frozen parents, factorial, budgets, seeds, eval floors,
  targets, selection rule. `budget.wall_clock_cap_seconds` is frozen by the
  benchmark before training and enforced by the trainer.
- `PROTOCOL.md` — frozen design, selection ladder, targets (brief S7/S9).
- `HYPOTHESES.md` — H1-H6 with support/refutation criteria.
- `M004_ADDENDUM.md` — three M004 corrections (wall-clock overrun, BPB
  breach seed 0, oracle-length fixed evaluation).
- `src/models.py` — byte-identical to M003 hybrid (verified at freeze);
  unchanged architecture.
- `src/procedural_m003_frozen.py` — byte-identical copy of the M003 frozen
  procedural generator (original recipe; conditions A/C).
- `src/procedural_m005.py` — diversified training families (B/D), EOA
  insertion, and the 16-split evaluation generator (selection floor
  7,000,000, test floor 6,000,000; split seed = floor + split index).
- `src/checkpoints_m005.py` — atomic training checkpoints
  (`aether-m005-training-v1`) + weights-only inference exports
  (`aether-m005-inference-v1"`), identity-validated exact resume.
- `src/common_m005.py`, `src/stream_data_m005.py`, `src/mixed_source.py` —
  paths/corpus/model helpers, bounded-memory streaming source, frozen-ratio
  natural/procedural mixture.
- `scripts/` — `benchmark_m005.py` (end-to-end throughput -> frozen cap),
  `train_m005.py` (8 factorial trajectories, exact resume, enforced cap),
  `evaluate_m005.py` (selection/test protocols), `select_m005.py`
  (validation-only selection), `package_m005.py` (private owner package).
- `package/aether_infer.py` — offline inference CLI (continue + qa modes).
- `data/manifest.json` — byte-identical to M004 (305 train / 40 validation /
  40 test; SHA-256 per document). Provenance: `data/PROVENANCE.md`.
- `results/` — raw training metrics, milestone checkpoints (git-ignored),
  evaluation records, `selection.json`, compute accounting. Weights are
  private and never committed.
- `report/M005_REPORT.md` — final report (brief S11 questions).

Commands (from repo root, `py -3`):
- Tests: `py -3 -m unittest discover -s models/aether-micro-005/tests -v`
- Benchmark: `py -3 models/aether-micro-005/scripts/benchmark_m005.py`
- Train one trajectory:
  `py -3 models/aether-micro-005/scripts/train_m005.py --parent-seed 0 --condition A`
  (re-running resumes from the latest milestone checkpoint; a completed
  trajectory refuses to restart.)
- Evaluate: `py -3 models/aether-micro-005/scripts/evaluate_m005.py --weights <path> --mode selection`
- Select: `py -3 models/aether-micro-005/scripts/select_m005.py`
- Package: `py -3 models/aether-micro-005/scripts/package_m005.py --weights <selected>`

Invariants: selection seeds (7M+) never influence training; test seeds (6M+)
run only after `selection.json` is frozen; every generated answer comes from
learned weights (no parsing/lookup/symbolic solvers anywhere); fixed-length
evaluation always labelled oracle-length/historical.
