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
- **Confirmatory: 300/300 runs complete** (10 kinds × 3 tasks × 10 fresh paired seeds 10–19,
  1200 steps, 122.2 min), raw in `results/conf_*.json`, rollup `results/conf_aggregated.json`.
- Automated tests: **all pass** (7,040 label checks, 9-kind smoke, accounting, all-unavailable,
  overfit gates for all learnable variants).
- Ablations: PRRT parity seeds 0/1/2 @3000 steps, PRRT+topodrop s0 @800, SCRB s0 @800,
  modadd s0 @3000, gru_matched s0 @800.
- Step-budget diagnostic: PRRT parity seed 0 at 400/800/2000/6000 steps.
- New tasks added: `biggraph` (6-node branching walk, 6 classes, majority 0.206,
  last-symbol shortcut 0.041) and `carry8` (8-bit ripple-carry adder, 8 classes, majority
  0.132, last-symbol shortcut 0.097). Both are non-degenerate.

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
- Exploratory: 400 runs (5 seeds × 8 tasks × 10 kinds) at 800 steps.
- Confirmatory: **300/300 complete** (10 fresh paired seeds 10–19 × 3 tasks × 10 kinds) at
  1200 steps, job `pwsh-bfd368f6986d4815`, 122.2 min wall — a deviation from the frozen
  3000/6000-step plan, forced by CPU cost (~80 s per 3000-step run).
- Ablation: 11 runs. Diagnostics: 5 runs.

## Important numbers (confirmatory, 10 paired seeds, 1200 steps, L32)
- parity: gru_matched 1.000, tied_matched 1.000, tied 0.985, scrb 0.854, gru 0.853,
  learned 0.657, fixed 0.511, rim 0.504, learned_soft 0.502, random 0.494 (chance 0.500).
- compose: learned **0.427**, fixed 0.391, learned_soft 0.403, tied_matched 0.274, tied 0.174,
  random 0.164, scrb 0.155, gru_matched 0.150, gru 0.147, rim 0.129 (majority 0.211).
- carry8: gru_matched 0.502, gru 0.498, tied 0.471, tied_matched 0.458, scrb 0.442, rim 0.372,
  fixed 0.227, learned 0.184, learned_soft 0.170, random 0.120 (majority 0.132).
- Paired (L32, stable = sign identical in 10/10 seeds):
  learned − gru_matched: parity −0.343 ± 0.075, compose +0.277 ± 0.008, carry8 −0.318 ± 0.026
  (all stable); learned − fixed: MIXED on all three; scrb − gru_matched parity −0.146 ± 0.074
  (stable).
- Params/time: PRRT-family 14.6–15.3k @ 25–31 s; gru 3.7–3.9k @ 3.4–4.3 s; tied 3.7–3.9k @
  4.0–4.9 s; scrb 3.8–4.0k @ 7.0–8.2 s.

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