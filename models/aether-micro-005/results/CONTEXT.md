# M005 results/

Raw experimental evidence (committed except weights/checkpoints).

- `runs/<run>/` — per-trajectory `summary.json`, `train_metrics.jsonl`
  (with resume-marker lines), milestone weights/training checkpoints
  (git-ignored via root `*.pt` + local `.gitignore`).
- `evals/selection/`, `evals/test/` — evaluation JSON + raw per-item
  records. Test evals run ONLY after `selection.json` is frozen.
- `selection.json` — frozen validation-only ranking (PROTOCOL.md S8).
- `compute/benchmark.json` — end-to-end benchmark behind the frozen
  wall-clock cap. `RESOURCE_ACCOUNTING.md` (repo-root of this folder)
  summarises bytes, seconds, and EOA accounting.

Verify artifacts (hashes in summaries/evals) before reporting completion.
