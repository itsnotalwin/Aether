# AETHER-M003 handoff

Branch: `research/aether-micro-003` (base: verified M002 commit
8197852d5c081b214e96cd357378bce917112ac4). Directory: `models/aether-micro-003/`.
M001/M002 code, history, and checkpoints untouched. No PR merged.

## Status: complete, criteria mostly NOT met (reported honestly)

All 12 main trajectories trained (10M bytes each), formally evaluated,
aggregated, and selection/ packaging done on validation evidence only.
Frozen exploratory criteria: 2 of 8 pass for hybrid+mixed group means
( beats conv+mixed by >=10pp; natural BPB within 5% of control). The
50% exact-copy primary criterion fails (group mean 0.121; best single
checkpoint 0.242). Budgets/thresholds were not changed after results.

Deliverable model: hybrid+mixed seed1 best-validation checkpoint,
packaged locally in `model_package/` (weights ~1.35 MB, SHA-256 manifest
included). Weights are local/gitignored - do not publish without owner
approval. Strongest M002 checkpoint remains runnable separately; M003 did
not overwrite it.

## Key findings (details in report/EVALUATION.md)

1. Natural-only training never yields retrieval (0.000 exact everywhere).
2. Retrieval-oriented training is necessary but not sufficient: 5 of 6
   mixed checkpoints still scored 0.000 exact-copy.
3. Only hybrid+mixed seed1 learned exact regeneration (0.242 exact,
   0.563 per-byte, flat across distances 0-127 bytes). Same-cell seed0
   failed; pure transformer+mixed and conv+mixed failed. Treat as an
   architecture x data x seed interaction, n=2.
4. Zero transfer to held-out templates for all checkpoints.
5. Counterfactual answers change with the stored value (0.984 selected)
   but both-exact is 0.023 - dependence without reliability.
6. Language: all models 2.27-2.48 test BPB, beat trigram baseline (2.871);
   mixed training costs ~+1-3% BPB. Attention gives small natural-context
   gains (~0.05 bits 9->128); conv gives ~0.005.

## Files that matter

- `config.json`, `PROTOCOL.md`, `ARCHITECTURE.md` - frozen protocol/spec.
- `results/evaluation.json` - per-checkpoint formal evaluation (identity
  flags corrected; see LIMITATIONS.md).
- `results/aggregates.json`, `report/TABLES.md` - group tables + criteria.
- `results/model-selection.json` - validation-only selection record.
- `model_package/` - packaged weights + architecture/metadata + SHA256SUMS.
- `report/MODEL-CARD.md`, `EVALUATION.md`, `LIMITATIONS.md` - this handoff's
  companions.

## Reproduce

    py -3 -m unittest discover -s tests -v
    py -3 src/run_matrix.py --phase main
    py -3 src/evaluate.py --runs results/runs/main_* --out results/evaluation.json
    py -3 src/aggregate.py --evaluation results/evaluation.json --out results/aggregates.json
    py -3 src/select_model.py --runs results/runs/main_* --out results/model-selection.json
    py -3 src/export_package.py --selection results/model-selection.json
    py -3 src/infer.py --checkpoint model_package/aether_micro003.weights.pt --prompt "Alice was beginning"

Training streams public-domain text incrementally (cache-preferred) and
generates procedural data on the fly; no paid APIs, no pretrained weights.

## Defects fixed during close-out (all committed with tests)

- evaluate.py identity check hashed full run.json instead of the frozen
  run_identity subset; corrected, all 12 validate, flags patched.
- aggregate.py: missing `_distance_ge64_exact` helper + undefined
  `conv_mixed` reference; implemented, criteria now compute from real schema.
- aggregate.py table literals emitted U+FFFD; made ASCII-safe, regenerated.

## Stop point

Per tasking, work stops after M003. Open avenues (new protocol required):
more seeds for the hybrid+mixed cell, template-diversity curricula for
transfer, distance-stratified budgets, and any budget increase - each needs
a frozen protocol before training, not a post-hoc adjustment.
