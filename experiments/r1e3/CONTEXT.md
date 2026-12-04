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
- `run_experiments.py` — batch orchestrator for grids, writes raw JSON.
- `aggregate.py` — roll raw JSON up to means/SD/paired stats + tables.
- `results/` — raw per-run JSON (committed, small) and aggregated summaries.
- `RESULTS.md`, `LIMITATIONS.md`, `HANDOFF.md` — interpretation and handoff.

## Dependencies / interfaces
PyTorch (CPU), Python 3.12, stdlib only otherwise. Imports nothing from the private vault.
Consumes the public research in `../../research/` and the R1.E0–E2 lessons; does not modify
historical experiments or their result files.

## Make / test changes
```sh
python experiments/r1e3/tests.py            # functional + label + overfit
python experiments/r1e3/train.py --smoke    # tiny end-to-end
python experiments/r1e3/run_experiments.py --group exploratory
python experiments/r1e3/aggregate.py
```
Do not commit trained weights. Do not claim superiority without matched-budget evidence.
Preserve negative results. All runs are exploratory until the confirmatory protocol is frozen
and executed with fresh paired seeds.