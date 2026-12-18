# R1.E3 — Limitations

## Scale
- **CPU-only.** NVIDIA G210 present but unusable (legacy card, `nvidia-smi` fails). No GPU
  results. All timings are single-thread CPU on an i5-9400F.
- Model class is tiny: ≤15.6k parameters, width 24, 4 modules, sequence length ≤8 in training.
  Nothing here licenses claims about scale.
- 8 tasks only. `graph` is degenerate (majority = 1.0). `modadd` and `multop` are unsolved by
  every architecture, so they cannot discriminate architectures in this report.

## Statistical power
- Exploratory grid = **5 seeds**. Paired SEs are large; the parity contrast is bimodal
  (2/5 seeds learn, 3/5 at chance). No significance is claimed anywhere.
- Confirmatory protocol (≥10 fresh paired seeds, seeds 10–19, frozen 6000-step budget) is
  written in EXPERIMENT-PLAN.md and `confirm.py` but **has not been executed**.

## Budget sensitivity (the biggest caveat)
- The grid uses 800 steps. `learned` parity reaches 1.000 at 2000–6000 steps and 0.514 at 400.
  **The 800-step grid under-trains PRRT by ~2.5×.** Cross-architecture comparisons at a single
  under-trained budget are therefore not safe; they measure optimization speed as much as
  capability. `gru_matched` at 800 steps/seed0 is 0.467 while its 5-seed mean is 0.893,
  showing the same instability in the baseline.

## Compute accounting
- **No FLOP counts were measured.** `active_parameters` is an analytic parameter count, not an
  operation count. No FLOP-matched claim is made.
- Wall-clock per step is dominated by Python overhead in the sparse path (per-module
  `index_copy` loops), so the 7–9× slowdown is partly an implementation artifact, not a
  fundamental cost of sparsity. A fused sparse kernel would change this.
- Peak RAM/VRAM: `resource` is Unix-only; `_peak_kb()` returns 0 on Windows, so measured peak
  memory is **unavailable**. Only parameter counts and storage size are reported.
- No latency distribution (only mean per-run wall time), no batch-size sweep.

## Fault tolerance
- Simulated availability only. Not a real network/internet reliability test.
- Tested: per-example random masks, fixed whole-module removal, complete unavailability.
  **Not tested:** module disappearance mid-computation (the architecture is synchronous, so
  this is not yet meaningful), correlated failures, adversarial removal.
- Complete unavailability is handled explicitly (emergency module 0) and **fails at chance**;
  this is reported as a negative result, not hidden.

## Specialization
- Module swapping and duplication ablations are **not implemented**.
- Route-distribution-by-operation tables are not produced (only aggregate entropy and
  per-module removal). Functional similarity between modules is not measured.
- Specialization evidence is limited to the change in which modules are load-bearing under
  topology-dropout training.

## Architecture
- PRRT is synchronous: one symbol per step, one module per step. No repeated passes over the
  same symbol (no adaptive depth) in variant A; only variant B (SCRB) has adaptive depth.
- The router sees only `[z; e]` (or `z`) with a single linear layer — deliberately minimal.
  A more expressive router might change the learned-vs-fixed conclusion; untested.
- `learned_soft` (soft mixture) is at chance on parity/resetfree, so the failure is not only
  the hard straight-through estimator.
- Only one width/module/hop configuration. No hyperparameter sweep.

## Reproducibility
- No trained weights are published (per assignment rule).
- Raw results are 400 JSON files (~1 MB total) plus diagnostics; `aggregated.json` is derived.
- `resource`-based memory measurement is absent on Windows; a Linux run would be needed for
  peak-RSS numbers.