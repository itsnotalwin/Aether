# AETHER-X001 — context

Independent research assignment inside AETHER: can independently trained neural modules
cooperate through a standardized latent interface without global retraining?

**Status:** pre-registered exploratory plan written 2026-12-07, before substantive training.
Branch `research/aether-x-001`, isolated worktree; does not touch `research/deepseek-aether-001`.

## Layout
- `EXPERIMENT-PLAN.md` — frozen protocol, systems, budgets, predictions, stopping rules.
- `HYPOTHESES.md` — H1–H7 with operational falsification criteria.
- `ARCHITECTURE.md` — module, codec, adapter, packet and runtime design.
- `PROTOCOL.md` — versioned latent packet wire format and compatibility rules.
- `src/` — tasks, reference solvers, models, training, evaluation, runners, aggregation.
- `tests/` — independent solver checks, overfit tests, leakage and byte-accounting tests.
- `results/raw/` — one JSON per run; `results/aggregated/` — derived tables.
- `RESULTS.md`, `LIMITATIONS.md`, `CONTRIBUTION.md`, `HANDOFF.md` — written after runs.

## How to run
```sh
py -m pytest experiments/aether-x001/tests -q
py experiments/aether-x001/src/runner.py --phase smoke
py experiments/aether-x001/src/runner.py --phase main --seeds 0 1 2 3 4
```

## Hard constraints
R0 only; CPU only; one thread; no downloads; no weight publication; no networking.
The runtime never receives the symbolic state between modules. The reference solver is
used only for labels and scoring. All results, including failures, are preserved.
