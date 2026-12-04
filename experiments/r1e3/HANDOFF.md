# R1.E3 — Handoff

## What was implemented
`experiments/r1e3/` — encoder-free packet-routed computation, 10 model kinds, 8 procedural
tasks, full baselines, fault-tolerance harness, accounting, 400-run exploratory grid.

| file | role |
|---|---|
| `ARCHITECTURE.md` | math for PRRT (variant A) and SCRB (variant B) + all baselines |
| `HYPOTHESES.md` | H1–H8 with the decision rule fixed before testing |
| `EXPERIMENT-PLAN.md` | frozen plan: configs, seeds, metrics, success/failure criteria |
| `CONTEXT.md` | folder context (repo convention) |
| `data.py` | 8 generators + independent `reference()` + `validate_all()` (5120 labels) |
| `models.py` | PRRT (learned/learned_soft/fixed/random), SCRB, GRU, Tied, RIM, matched controls |
| `train.py` | single (kind, task, seed) runner → one JSON, no weights |
| `run_grid.py` | resumable 400-run driver |
| `confirm.py` | confirmatory driver (fresh paired seeds, frozen budget) |
| `ablate.py` | removal / per-example-mask / complete-unavailability harness |
| `aggregate.py` | `results/aggregated.json` + paired contrasts |
| `tests.py` | labels, smoke, accounting, all-unavailable, overfit gates |
| `RESULTS.md` `LIMITATIONS.md` `CONTRIBUTION.md` | report, caveats, paper contribution |

## What was actually tested
- **Exploratory grid: 400/400 runs complete** (10 kinds × 8 tasks × 5 seeds 0–4, 800 steps).
  3817 s wall, 10.24 M training examples, CPU-only, single-thread.
- Automated tests: **all pass** (5120 label checks, 9-kind smoke, accounting, all-unavailable,
  overfit gates for all learnable variants).
- Ablations: PRRT parity seeds 0/1/2 @3000 steps, PRRT+topodrop s0 @800, SCRB s0 @800,
  modadd s0 @3000, gru_matched s0 @800.
- Step-budget diagnostic: PRRT parity seed 0 at 400/800/2000/6000 steps.
- Confirmatory pilot: **started but incomplete** (31/400 runs, seeds 10–14, 2000 steps; job
  died with the session). Those 31 JSONs are valid but excluded from all conclusions. See
  `results/CONFIRMATORY-STATUS.md`.

## What succeeded
- Encoder removal works mechanically: PRRT is a genuine per-symbol transition model with no
  whole-sequence encoder, 14.7k total / 3.9k active parameters.
- **SCRB (variant B) is the strongest positive result**: 3.8k params, 4.5 s/run, parity
  **0.999** at L32 and **0.997** at L128 (vs 0.807 for a 3.7k GRU, 0.893 for a 14.9k matched
  GRU). Shared-weight blackboard computation beats both dense and routed baselines on parity
  at 1/4 the params and 1/4 the wall clock.
- `learned − gru` on **compose = +0.206 ± 0.039** (n=5): the one consistent routing win.
- Topology dropout improves 25%-mask accuracy (0.762 → 0.865) and redistributes essential
  modules — real functional specialization, though seed-dependent.

## What failed
- **Learned routing does not beat fixed routing reliably.** parity +0.201 ± 0.126 but bimodal
  (2/5 seeds learn, 3/5 at chance). `learned_soft` is at chance on parity/resetfree (0.484).
- **No full fault tolerance.** Complete module unavailability = 0.494–0.543 (chance) for PRRT.
  The emergency fallback does not preserve computation. Reported as a negative result.
- **modadd and multop unsolved by every architecture** (best 0.102 vs majority 0.116). The task
  suite does not yet contain a discriminating arithmetic task.
- **graph is degenerate** (majority 1.0) — a non-result.
- **No parameter-matched advantage**: PRRT (14.7k/3.9k) is slower in wall clock than
  gru_matched (14.9k) at equal params and only wins on compose.
- 800-step budget under-trains PRRT ~2.5× (0.514 @400 → 1.000 @2000), so single-budget
  comparisons are unsafe.

## Run counts
- Exploratory: 400 runs (5 seeds × 8 tasks × 10 kinds).
- Ablation: 11 runs. Diagnostics: 5 runs. Confirmatory pilot: 400 runs (in progress).
- Cumulative AETHER count rises from 185 → 585 exploratory + 400 confirmatory-pilot.

## Important numbers
- PRRT parity: 0.702 (L32) / 0.713 (L128) @800; 1.000 @2000+.
- SCRB parity: 0.999 / 0.997 @800, 3843 params, 4.5 s.
- gru parity 0.807, gru_matched 0.893, tied 0.791, tied_matched 0.896, rim 0.514, fixed 0.502,
  random 0.486, learned_soft 0.484 (all @800, L32).
- compose: learned 0.344, tied 0.306, fixed 0.301, learned_soft 0.265, tied_matched 0.258,
  scrb 0.155, gru 0.138, gru_matched 0.136, random 0.139, rim 0.117 (majority 0.210).
- Inference sparsity 3.8×; wall-clock penalty 7–9× vs dense GRU.

## Resource consumption
- 63.7 min grid + ~15 min ablations/diagnostics on 1 CPU thread; no GPU; no paid compute;
  no network fetches; no weights stored. Peak memory not measurable on Windows (`resource`
  is Unix-only) — see LIMITATIONS.md.

## Known bugs / gaps
- `resource.getrusage` unavailable on Windows → peak RSS reported as 0.
- Sparse PRRT eval is Python-loop bound; the 7–9× slowdown is partly implementation overhead.
- Module swap/duplication ablations not implemented.
- Route-distribution-by-operation tables not produced.
- No FLOP counts; `active_parameters` is analytic only.

## Unresolved questions
1. Does a more expressive router close the learned-vs-fixed gap, or is the gap intrinsic?
2. Is SCRB's parity success specific to parity, or does it extend to modadd/compose with more
   capacity or a better halting rule?
3. Why is the essential-module subset seed-dependent? Is there a symmetry-breaking
   explanation, and does it vanish with more seeds?
4. Can any architecture in this family learn modular arithmetic at this scale?

## Commit / branch
- Branch: `research/deepseek-aether-001`, base commit `53e16eb`.
  Content commit `0505b66`; subsequent commits only correct this handoff's own hash line, so
  the branch head advances (`f18b65e`, then `105eb1e`). Use `git log` on the branch for the
  authoritative head at review time.
- Pushed to `origin` and verified: `refs/heads/research/deepseek-aether-001` exists and
  matches the local `HEAD`.
- Pull request: **https://github.com/itsnotalwin/Aether/pull/1** (state OPEN, base `main`,
  head `research/deepseek-aether-001`, mergeable). **Not merged.**

## Reproduction
```bash
python experiments/r1e3/tests.py            # all gates
python experiments/r1e3/run_grid.py --steps 800 --seeds 0,1,2,3,4
python experiments/r1e3/ablate.py --kind learned --task parity --seed 0 --steps 3000
python experiments/r1e3/aggregate.py
python experiments/r1e3/confirm.py --seeds 10,11,12,13,14 --steps 2000
```

## Recommended next experiment
Run the frozen confirmatory protocol (seeds 10–19, 6000 steps, learned/learned_soft/fixed/
random/scrb/gru/gru_matched) on **parity + compose only**, then add a non-degenerate
arithmetic task (e.g. modular addition with a carry chain that cannot be read off the last
symbol) before drawing any architecture-level conclusion. SCRB should be the reference
positive control; PRRT should be tested with an expressive router before being judged.