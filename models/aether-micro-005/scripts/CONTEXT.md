# M005 scripts/

Runnable drivers (each inserts `src/` on sys.path).

- `benchmark_m005.py` — times the conservative end-to-end path (train steps
  + periodic validation + milestone saves + JSONL) and freezes
  `budget.wall_clock_cap_seconds` (1.5x) in `../config.json` BEFORE
  substantive training. Writes `../results/compute/benchmark.json`.
- `train_m005.py --parent-seed {0,1} --condition {A,B,C,D}` — one factorial
  trajectory (1,220 steps). Exact resume from the latest milestone training
  checkpoint (identity-validated); completed runs refuse to restart; wall
  cap enforced cumulatively (`status=wall_clock_cap_exceeded` preserves
  partial evidence). Paired seeds: natural `950000+parent*1000`, mixture
  `+100` (identical A-D); procedural via `make_procedural_source`.
- `evaluate_m005.py --weights <p> --mode {selection,test}` — full protocol:
  validation+test BPB, context sweep, 16 procedural splits (fixed oracle +
  free EOA), language samples; writes JSON + raw records under
  `../results/evals/<mode>/`. Seeds: floor 7,000,000 (selection) / 6,000,000
  (test) + split index; 256 items/split.
- `select_m005.py` — frozen validation-only ladder (PROTOCOL.md S8) over
  8x3 milestone selection evals; writes `../results/selection.json`.
- `package_m005.py --weights <selected>` — builds the private owner package
  in `../package-out/` (weights, CLI, card, manifest) — git-ignored.

Test changes: smoke with `--max-steps 5` / `--max-items 8` and a throwaway
`--out-dir`; never smoke into canonical run dirs.
