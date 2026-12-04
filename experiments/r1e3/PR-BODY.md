## R1.E3 — Encoder-free packet-routed computation

Branch `research/deepseek-aether-001`, base `53e16eb`, head `0505b66`.

### Why
R1.E2 showed the shared GRU encoder alone solved every task, so packet routing could not be
credited. R1.E3 removes that encoder entirely: modules now consume the raw symbol embedding and
the latent state at every step.

### What is in `experiments/r1e3/`
- **Variant A — PRRT**: `z_t = Σ_i π_i f_i(z_{t-1}, e_t)`, learned/fixed/random routing, hard
  top-1 straight-through or soft mixture, dense training / sparse inference, explicit emergency
  module for complete unavailability. 14,718 total / 3,918 active parameters.
- **Variant B — SCRB**: one shared GRU cell applied to K role-tagged blackboard cells, sequence
  ingested symbol-by-symbol, then adaptive-depth settling with learned halting and a ponder
  cost. 3,843–4,284 parameters.
- **Baselines**: GRU, weight-tied, RIM (Goyal et al. 2019), plus `gru_matched` (14,898) and
  `tied_matched` (14,645–15,227) parameter-matched controls.
- **Tasks**: parity, modadd, state, resetfree, recall, compose, multop, graph — all with an
  independent pure-Python reference (`validate_all()` checks 5,120 labels).
- **Harness**: `run_grid.py`, `confirm.py`, `ablate.py`, `aggregate.py`, `tests.py`.

### Results (exploratory, 400 runs = 10 kinds × 8 tasks × 5 seeds, 800 steps)
| kind | params | s/run | parity L32 | parity L128 | compose L32 |
|---|---|---|---|---|---|
| learned (PRRT) | 14.7k/3.9k | 8.5 | 0.702 | 0.713 | 0.344 |
| learned_soft | 14.7k/3.9k | 8.8 | 0.484 | 0.508 | 0.265 |
| fixed | 14.7k/3.9k | 8.7 | 0.502 | 0.501 | 0.301 |
| random | 14.7k/3.9k | 8.9 | 0.486 | 0.500 | 0.139 |
| scrb | 3.8–4.3k | 4.5 | **0.999** | **0.997** | 0.155 |
| gru | 3.7–4.1k | 2.1 | 0.807 | 0.806 | 0.138 |
| gru_matched | 14.9k | 2.4 | 0.893 | 0.904 | 0.136 |
| tied | 3.7–4.2k | 2.7 | 0.791 | 0.765 | 0.306 |
| tied_matched | 14.6–15.2k | 2.9 | 0.896 | 0.908 | 0.258 |
| rim | 15.1–15.6k | 11.0 | 0.514 | 0.517 | 0.117 |

Majority baselines: parity 0.515, compose 0.210, modadd 0.116, multop 0.219, graph 1.0.

### Findings
1. **Removing the encoder does make evaluation cleaner** — but the answer is mostly negative for
   routing: learned routing is *not* reliably better than fixed routing (parity +0.201 ± 0.126,
   bimodal: 2/5 seeds learn, 3/5 at chance).
2. **Modules can perform useful state transitions** — `state`, `resetfree`, `recall` are solved
   at 1.000 by every architecture including 3.9k-parameter PRRT.
3. **No parameter-matched advantage.** PRRT is 7–9× slower in wall clock than `gru_matched` at
   equal parameters and only wins on `compose` (+0.206 ± 0.039).
4. **Generalization to longer lengths is real but task-dependent**: solved tasks stay 1.000 at
   L128; unsolved tasks stay at chance.
5. **No full fault tolerance.** Complete module unavailability = 0.494–0.543 (chance) for PRRT.
   Per-example masks degrade smoothly; topology dropout improves the 25% case (0.762 → 0.865).
6. **Specialization is seed-dependent**: each seed finds a small essential subset (s0 {1,3},
   s1 {0}, s2 {2}) but the identity is not stable. SCRB's robustness is weight-sharing, not
   module-level fault tolerance.
7. **The 800-step budget under-trains PRRT ~2.5×** (0.514 @400 → 1.000 @2000), so single-budget
   comparisons measure optimization speed as much as capability.
8. **modadd and multop are unsolved by every architecture** (best 0.102 vs majority 0.116), and
   `graph` is degenerate (majority 1.0). The suite needs a non-degenerate arithmetic task.

### Not done
Confirmatory protocol (≥10 fresh paired seeds, 6000 steps) is frozen in `EXPERIMENT-PLAN.md`
and implemented in `confirm.py` but **not executed**; a 400-run pilot (seeds 10–14, 2000 steps)
is running and its results are not part of this commit's conclusions. No trained weights are
committed. No FLOP counts were measured (`active_parameters` is analytic).

### Reproduce
```bash
python experiments/r1e3/tests.py
python experiments/r1e3/run_grid.py --steps 800 --seeds 0,1,2,3,4
python experiments/r1e3/aggregate.py
```

Do not merge without review.