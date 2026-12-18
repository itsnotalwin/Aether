# R1.E4 — context

Corrective scientific revision following the immutable R1.E3 review at commit `66f39764c098784863e2fe3e22fcf321fbe58500` (tag `r1e3-reviewed-66f3976`). R1.E3 is historical exploratory evidence and is not edited.

## Layout
- `AUDIT.md`, `CORRECTIONS.md`: verified defects and their fixes.
- `EXPERIMENT-PLAN.md`, `HYPOTHESES.md`, `ARCHITECTURE.md`: staged protocol and model definitions.
- `src/`: corrected tasks, models, runner, accounting, evaluation and aggregation.
- `tests/`: standard-library `unittest` regression, gradient, label, shortcut and resume tests.
- `configs/`: versioned experiment plans; confirmatory configurations are frozen before use.
- `results/`: validation, raw per-run JSON and derived aggregates; failed runs are retained.
- `RESULTS.md`, `LIMITATIONS.md`, `CONTRIBUTION.md`, `HANDOFF.md`: evidence-bounded report.

## Interfaces
Task generators return `(x, y)` int64 CPU tensors and accept a `torch.Generator`; independent pure-Python solvers validate labels. Models return `(logits, info)` with explicit routing, failure and computation accounting. The runner reuses only exact canonical-configuration matches.

## Run / test
Run from the repository root with Python 3.12 and CPU PyTorch:
```sh
py -m unittest discover -s experiments/r1e4/tests -v
py experiments/r1e4/src/validate.py
```
No substantive training is permitted until Stage A/B checks pass. Use one CPU thread for measured runs. Preserve every result and never claim confirmatory status for a changed or incomplete protocol.
