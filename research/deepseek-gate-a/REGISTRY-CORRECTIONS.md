# Registry corrections — Gate A (2026-12-07)

Scope: `research/consolidation/EXPERIMENT-REGISTRY.json` (959 records: 717 R1.E3, 242 X001).
Branch: `research/deepseek-aether-001`. Base commit: `5aa0874ba62c1b277e8a7f2f8df9ca5644850b6f`.

## What was wrong

- **301 records carried `confirmatory: true`** — the 300 `conf_*.json` R1.E3 runs plus
  `conf_aggregated.json`. Every one of the 300 run originals records `"status": "exploratory"`.
  Per consolidation finding C-01, these are exploratory follow-up runs at **1,200 steps**
  (config `steps: 1200`), not the frozen confirmatory protocol (3,000 steps + seeds 100–109
  replication), which was never executed. The `conf_` filename prefix is a naming artifact,
  not evidence.
- **All 959 records had `task: null` and `seed: null`**, and X001 records had `exp: null`.
  The metadata existed in the originals but had never been copied into the registry.

## Evidence

- R1.E3 originals: 400 `run_*.json` (config steps 800), 300 `conf_*.json` runs
  (config steps 1200), 9 `ablate_*.json` — all 709 carry `"status": "exploratory"` and a
  `row` with `kind` / `task` / `seed`; run/conf rows also carry `config.steps`.
  Ablate rows have no `config`, so no steps value exists to copy.
- `conf_aggregated.json`: `{cells, contrasts, n_runs=300, required_seeds=10}` — an aggregate,
  no per-run metadata.
- X001 raw records (git objects on `origin/research/aether-x-001`): e2-style records carry
  top-level `task`, `system`, `seed`; e1-style records carry `validation.task` and no
  top-level seed/system.

## Changes (exact counts)

All 959 SHA-256 values were recomputed before writing (R1.E3 from disk bytes, X001 from
`git cat-file` bytes): **959/959 matched**. Metadata was populated only from original JSON
content — nothing was invented.

| Category | Change | Count |
|---|---|---:|
| `conf_*.json` runs | `confirmatory: true → false` | 300 |
| `conf_aggregated.json` | `confirmatory: true → false` | 1 |
| R1.E3 records | `recorded_status` from original `"status"` | 715 |
| R1.E3 records | `architecture` from `row.kind` | 715 |
| R1.E3 records | `task` from `row.task` | 715 |
| R1.E3 records | `seed` from `row.seed` | 715 |
| R1.E3 records | `steps` from `row.config.steps` (run_=800, conf_=1200) | 706 |
| X001 raw records | `exp` from filename experiment prefix (E1/E2/…) | 234 |
| X001 raw records | `task` from top-level `task` or `validation.task` | 234 |
| X001 raw records | `seed` from top-level `seed` | 233 |
| X001 raw records | `architecture` from top-level `system` (e2-style only) | 128 |

Registry `counts` unchanged (total 959, r1e3 717, x001 242); a `corrections` entry dated
2026-12-07 / Gate A was appended at top level.

## What remains null, and why

- `aggregated.json` and `conf_aggregated.json` (2 R1.E3 aggregates): no per-run
  task/seed/architecture/steps exist in the originals.
- 9 `ablate_*.json`: `steps` null (rows have no `config`).
- 8 X001 aggregates: left as-is (no per-run metadata in originals).
- 1 X001 e1 raw record: `seed` null (record has no top-level seed; not inferred from filename).
- 106 X001 e1-style raw records: `architecture` null (no `system` field; `validation.task`
  was used for `task` only).

## Standing rule

Filename prefixes are not evidence. Registry `confirmatory` status derives from record
contents plus the frozen protocol — a run is confirmatory only if its own record and the
frozen plan say so. Future registry builds must copy `status`, `row`, and `config` fields
from originals at indexing time rather than inferring from filenames.
