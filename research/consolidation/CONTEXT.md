# Consolidation CONTEXT — final scientific record (2026-12-07)

This folder is the documentation-only consolidation on branch `research/consolidation-001` (stacked on `research/deepseek-aether-001` @ `de419e8`). It adds **no** new training runs, merges, or PR closures. Raw evidence stays on its original branches/commits; see `REPOSITORY-INTEGRATION-PLAN.md`.

## Reading order for a fresh agent (no prior conversation needed)

1. `HANDOFF.md` — resume point, blockers, exact next commands (do not run training until §4/§5 gates clear).
2. `WORKING-MANUSCRIPT.md` — coherent preliminary report with negative findings and evidence boundaries.
3. `CLAIM-EVIDENCE-MATRIX.md` + `SCIENTIFIC-INTEGRITY-AUDIT.md` — what is supported, what was corrected.
4. `HYPOTHESIS-REGISTRY.md` — original hypothesis wording/IDs (R1.E3 H1–H8, X001 H1–H7, R1.E4 H1–H10) mapped to outcomes; RESULTS.md relabeling is flagged, not propagated.
5. `experiment-inventory.md` + `historical-record.md` + `EXPERIMENT-REGISTRY.json` — every run/record, including R1.E0/E1/E2.
6. `ARCHITECTURE-REGISTRY.md`, `BENCHMARK-REGISTRY.md`, `REPRODUCIBILITY-AUDIT.md`, `OPEN-QUESTIONS.md`, `RESEARCH-ROADMAP.md`, `NEXT-EXPERIMENTS.md`, `PUBLICATION-READINESS.md`.

## Conventions

- **Confirmatory** is reserved for frozen-protocol runs. R1.E3's 300 runs at 1,200 steps are *exploratory follow-up* (frozen plan was 3,000 steps + 6,000-step replication; see `SCIENTIFIC-INTEGRITY-AUDIT.md` C-01).
- Counts: 1,119 = documented runs/records (25 + 90 + 70 + 400 + 300 + 234), **not** 1,119 unique training runs (includes E2/E3/E4/E5/E6 evaluation records and diagnostics). `EXPERIMENT-REGISTRY.json` lists per-file records with SHA-256.
- Missing raw evidence is marked missing, never reconstructed (R1.E2 raw JSON; R1.E0/E1 per-run JSON).
- No novelty/efficiency/benchmark-superiority claims without measurement (repo AGENTS.md rule).

## Key commits

| Branch | Commit | Content |
|---|---|---|
| `main` / origin | `53e16eb` | Pre-experiment base |
| `research/deepseek-aether-001` | `66f3976` (tag `r1e3-reviewed-66f3976`) | R1.E3 exploratory + 1,200-step follow-up |
| `research/deepseek-aether-001` | `de419e8` | R1.E4 corrected infrastructure, 36 tests, 0 training runs |
| `research/aether-x-001` | `4c31a7a` | AETHER-X001 E1–E6/E8 + audit |
| `research/consolidation-001` | this branch | Documentation only |

## How to verify

- Aggregates: `experiments/r1e3/results/conf_aggregated.json`; X001 `results/aggregated/e{1,2,3,4,5,6,8}_summary.json` on `research/aether-x-001`.
- R1.E4 tests (validation only, no training): `py -m unittest discover -s experiments/r1e4/tests -v` from repo root.
