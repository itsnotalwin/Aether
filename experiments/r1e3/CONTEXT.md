# R1.E3 (deepseek-001) — context

Purpose: independent redesign of AETHER so the **neural modules themselves perform the
per-symbol computation**, removing the shared recurrent encoder that confounded R1.E0–R1.E2.
This directory is self-contained: plan, architecture, hypotheses, implementation, data
generators, baselines, tests, raw + aggregated results, and handoff.

## Key files
- `EXPERIMENT-PLAN.md` — frozen plan (hypotheses, variants, baselines, configs, metrics,
  success/failure criteria, budgets, stopping rules). Written before confirmatory runs.
- `HYPOTHESES.md` — falsifiable hypotheses H1–H8 mapped to tests.
- `ARCHITECTURE.md` — math for Variant A (PRRT) and Variant B (SCRB) and all baselines.
- `data.py` — deterministic procedural generators + independent reference label checks.
- `models.py` — all architectures (variants + baselines) with total/active param accounting.
- `train.py` — single experiment runner (one variant × task × seed), JSON output.
- `tests.py` — automated functional + label + overfit tests (`python -m ... tests`).
- `run_grid.py` — batch orchestrator for the exploratory grid, writes raw JSON, resumable
  (skips runs whose JSON already exists). (`run_experiments.py` is the earlier name; the
  committed driver is `run_grid.py`.)
- `confirm.py` — confirmatory driver: fresh paired seeds, frozen 6000-step budget, writes
  `results/conf_{kind}_{task}_{seed}.json`. Does not touch exploratory results.
- `ablate.py` — fault-tolerance / specialization harness (per-example masks, fixed whole-module
  removal, complete unavailability, per-module leave-one-out).
- `aggregate.py` — roll raw JSON up to means/SD/paired stats + tables.
- `results/` — raw per-run JSON (committed, small) and aggregated summaries;
  `results/CONFIRMATORY-STATUS.md` records that the confirmatory run is incomplete.
- `RESULTS.md`, `LIMITATIONS.md`, `HANDOFF.md` — interpretation and handoff.

## Dependencies / interfaces
PyTorch (CPU), Python 3.12, stdlib only otherwise. Imports nothing from the private vault.
Consumes the public research in `../../research/` and the R1.E0–E2 lessons; does not modify
historical experiments or their result files.

## Make / test changes
```sh
python experiments/r1e3/tests.py                                  # functional + label + overfit
python experiments/r1e3/train.py --kind learned --task parity --seed 0 --smoke
python experiments/r1e3/run_grid.py --steps 800 --seeds 0,1,2,3,4   # exploratory grid
python experiments/r1e3/ablate.py --kind learned --task parity --seed 0 --steps 3000
python experiments/r1e3/aggregate.py
python experiments/r1e3/confirm.py --seeds 10,11,12,13,14 --steps 2000   # confirmatory
```
Runtime: Python 3.12 + `torch>=2.5,<3` (CPU). No other third-party dependency; the repo-level
`requirements.txt` covers it. `resource.getrusage` is Unix-only, so peak-RSS is reported as 0 on
Windows (see LIMITATIONS.md).
Do not commit trained weights. Do not claim superiority without matched-budget evidence.
Preserve negative results. All runs are exploratory until the confirmatory protocol is frozen
and executed with fresh paired seeds.