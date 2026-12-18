# models/aether-micro-004/report — final report and evidence index

Purpose: the M004 close-out report (which continuation strategy genuinely
improved the model, remaining unreliable capabilities, whether scaling
beyond 333K parameters is justified) and pointers to every committed
evidence artifact.

## Key files

- `M004_REPORT.md` — methods summary, per-condition results tables
  (selection and final test, kept separate), success-criteria verdicts,
  negative findings, resource accounting, and reproducibility commands.
  Written only after `../results/selection.json` and final-test records
  are frozen; numbers must match the committed JSON records exactly.

## Make / test changes

Regenerate numbers from `../results/evals/selection/` and
`../results/evals/test/` records; never hand-edit results. Keep personal
machine paths out of committed metadata.
