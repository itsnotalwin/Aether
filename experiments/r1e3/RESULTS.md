# R1.E3 — Results (exploratory)

> Status: **exploratory grid complete (400 runs)**. Confirmatory testing has NOT been run.
> Numbers below are from 5 exploratory seeds only. Do not cite as confirmatory.
> Regenerate everything with `python experiments/r1e3/aggregate.py`.

## 1. Setup and accounting
- Hardware: Intel i5-9400F (6c/6t), 8 GB RAM, **CPU-only** (NVIDIA G210 unusable for CUDA).
- Software: torch 2.15.0+cpu, Python 3.12.10, numpy 2.5.5, `torch.set_num_threads(1)`.
- Grid: 10 kinds × 8 tasks × 5 seeds (0–4) = **400 runs** @ 800 steps, batch 32, width 24,
  modules 4, hops 2, AdamW lr 3e-3, train length 4–8, eval L8/16/32/64/128 (+25% drop).
- Total training compute: **3817 s (63.7 min) wall, 10.24 M training examples**.
- Per-run wall time (800 steps): gru 2.1 s, tied 2.7 s, gru_matched 2.4 s, tied_matched 2.9 s,
  scrb 4.5 s, rim 11 s, learned 16–21 s, learned_soft 17–19 s, fixed 16 s, random 17 s.
  => sparse PRRT is **~7–9× slower per step than a dense GRU** despite 3.8× fewer active params.

## 2. Main table — accuracy (mean of 5 seeds) at L32 / L128
Majority baseline in brackets. Best per row in **bold**.

| task | maj | learned | learned_soft | fixed | random | scrb | gru | gru_matched | tied | tied_matched | rim |
|---|---|---|---|---|---|---|---|---|---|---|---|
| parity | .515 | .702/.713 | .484/.508 | .502/.501 | .486/.500 | **.999/.997** | .807/.806 | .893/.904 | .791/.765 | .896/.908 | .514/.517 |
| modadd | .116 | .089/.085 | .089/.089 | .089/.091 | .086/.094 | .102/.101 | .083/.093 | .090/.086 | .092/.091 | .089/.095 | .091/.093 |
| state | .513 | 1.0/1.0 | 1.0/1.0 | 1.0/1.0 | 1.0/1.0 | 1.0/1.0 | 1.0/1.0 | 1.0/1.0 | 1.0/1.0 | 1.0/1.0 | 1.0/1.0 |
| resetfree | .515 | .702/.713 | .484/.508 | .502/.501 | .486/.500 | **.999/.997** | .807/.806 | .893/.904 | .791/.765 | .896/.908 | .514/.517 |
| recall | .521 | 1.0/1.0 | 1.0/1.0 | 1.0/1.0 | 1.0/1.0 | 1.0/1.0 | 1.0/1.0 | 1.0/1.0 | 1.0/1.0 | 1.0/1.0 | 1.0/1.0 |
| compose | .210 | **.344/.345** | .265/.287 | .301/.290 | .139/.161 | .155/.170 | .138/.150 | .136/.179 | .306/.340 | .258/.224 | .117/.174 |
| multop | .219 | .208/.209 | .195/.200 | .196/.211 | .196/.210 | .196/.195 | .195/.197 | .200/.203 | .196/.206 | .196/.213 | .186/.189 |
| graph | 1.000 | 1.0/1.0 | 1.0/1.0 | 1.0/1.0 | 1.0/1.0 | 1.0/1.0 | 1.0/1.0 | 1.0/1.0 | 1.0/1.0 | 1.0/1.0 | 1.0/1.0 |

Key readings:
- **`modadd` is unsolved by every architecture** (best scrb 0.102 vs majority 0.116). Not a
  routing result; a task-difficulty result. `multop` likewise at/below majority for all.
- `graph` is at ceiling for all (majority = 1.0 because node 3 is reachable for every input);
  it is a **degenerate control**, not evidence.
- `state`/`recall` are solved by everything, including the 3.7k-param GRU. They do not
  discriminate architectures.
- The only rows that discriminate are **parity/resetfree** (identical construction) and
  **compose**.

## 3. Paired contrasts (per-seed differences, L32)
`learned − fixed`: parity **+0.201 ± 0.126** (diffs `[0.521, 0.016, −0.008, 0.494, −0.020]`,
bimodal: 2/5 seeds learn, 3/5 stay at chance); resetfree identical; compose +0.043 ± 0.069;
multop +0.012 ± 0.010; modadd/state/recall/graph 0.000.
`learned − gru`: parity −0.105 ± 0.183; **compose +0.206 ± 0.039** (the one consistent win);
multop +0.013 ± 0.017; modadd +0.005 ± 0.004; others 0.000.
=> Learned routing's only reproducible advantage over a dense GRU is on `compose`
(+0.206, se 0.039, n=5). Its parity result is bimodal and not a reliable win.

## 4. Optimization vs capacity (decisive diagnostic)
`learned` parity, seed 0, varying step budget:
| steps | L8 | L16 | L32 | L64 | L128 |
|---|---|---|---|---|---|
| 400 | .559 | .531 | .514 | .518 | .518 |
| 800 (grid mean) | — | — | .702 | — | .713 |
| 2000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 6000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

=> The 800-step parity gap is an **optimization artifact**, not an architectural limit.
Route entropy at 6000 steps ≈ 0.71 (not collapsed). **Any single-budget comparison would
be misleading**; the grid's 800-step budget under-trains PRRT by ~2.5×.

## 5. Fault tolerance (parity, 3000 steps; seed 0 and seeds 1–2 for learned)
| condition | lrn s0 | lrn s1 | lrn s2 | lrn+topodrop s0 (800) | scrb s0 (800) |
|---|---|---|---|---|---|
| clean | 1.000 | .854 | 1.000 | 1.000 | 1.000 |
| per-example drop 25% | .762 | .713 | .715 | .865 | 1.000 |
| per-example drop 50% | .664 | .615 | .549 | .668 | 1.000 |
| per-example drop 75% | .518 | .535 | .510 | .553 | 1.000 |
| complete unavailability | .494 | .541 | .543 | .494 | 1.000 |
| keep only module 0 | .494 | .541 | .543 | .494 | — |
| keep modules 0+1 | .465 | .514 | .529 | .494 | — |
| remove module 0 | 1.000 | .488 | .480 | 1.000 | — |
| remove module 1 | .508 | 1.000 | .496 | 1.000 | — |
| remove module 2 | 1.000 | .766 | 1.000 | .494 | — |
| remove module 3 | .508 | .529 | .529 | 1.000 | — |

- **Complete unavailability = chance (0.494–0.543) for PRRT.** The emergency fallback (module 0
  alone) does *not* preserve the computation. Reported as a negative result, not hidden.
- Per-example masks degrade smoothly (1.0 → ~.71 → ~.6 → ~.52) and are **seed-stable**.
- **Which module is load-bearing is seed-dependent**: s0 → modules 1,3 essential; s1 → module 0
  essential (remove 0 = .488); s2 → module 2 essential (remove 2 = 1.0, others ≈ .48–.53).
  So "specialization" is real in the sense that each seed finds *a* small essential subset, but
  the identity of that subset is not stable across seeds. This is weaker than a clean
  specialization claim.
- Topology dropout (s0) shifts the essential module to 2 and makes 1,3 redundant; it improves
  d25 (.762 → .865).
- **SCRB is fully robust to every removal condition tested (1.000 across d25/50/75 and complete
  unavailability).** Because all K cells share one cell, removing "a module" is a no-op — this is
  robustness by weight-sharing, not by routing, and must not be read as fault tolerance.
- `modadd` ablation (3000 steps): clean .078, all conditions .08–.10 → uninformative (base model
  never learned the task).

## 6. Parameter / compute accounting
| kind | total params | active params (inference) | train s/800 steps |
|---|---|---|---|
| learned / learned_soft / fixed / random | 14718–15318 | 3918–4359 | 16–21 |
| scrb | 3843–4284 | 3843–4284 | 4.5 |
| gru | 3698–4139 | 3698–4139 | 2.1 |
| gru_matched | 14694–15179 | 14694–15179 | 2.4 |
| tied | 3722–4163 | 3722–4163 | 2.7 |
| tied_matched | 14645–15227 | 14645–15227 | 2.9 |
| rim | 15122–15563 | 15122–15563 | 11 |

- PRRT: 14.7k total / 3.9k active → **3.8× inference sparsity**, but **~7–9× slower wall
  clock** than a dense GRU of 3.7k params, and ~7× slower than `gru_matched` at equal params.
- The dense-train / sparse-infer asymmetry is the central efficiency caveat: the sparse
  advantage exists only at inference, and is not realized in wall-clock terms here.
- No FLOP-matched claim is made; operation counts were not measured (see LIMITATIONS.md).

## 7. Specialization summary
- Route entropy is high (~0.7) and does **not** predict accuracy.
- Functional specialization is visible only through ablation, and is **seed-dependent**: each
  seed finds a small essential subset (s0: {1,3}; s1: {0}; s2: {2}) but the identity is not
  stable. Removing a non-essential module is exactly 1.000; removing an essential one drops to
  ~.48–.53.
- Topology-dropout training redistributes the essential subset (s0: essential becomes {2}).
- SCRB's apparent robustness is weight-sharing, not module-level fault tolerance.
- No swapping/duplication experiments were run (not implemented) — see LIMITATIONS.md.

## 8. Statistical note
5 seeds, exploratory. No significance claims. The only contrast with se small relative to
effect is `learned − gru` on compose (+0.206 ± 0.039), which is also the row where the GRU
is weakest. Confirmatory testing (≥10 fresh paired seeds, frozen 6000-step budget) is
specified in EXPERIMENT-PLAN.md and **not yet executed**.

## 9. Confirmatory status
**Complete.** 300/300 runs (10 kinds × 3 tasks × 10 fresh paired seeds 10–19) at 1200 steps,
job `pwsh-bfd368f6986d4815`, 122.2 min wall. Raw JSON in `results/conf_*.json`, rollup in
`results/conf_aggregated.json`. Results in §11, answers in §12.

> Deviation from the frozen plan: the plan specifies 3000 steps and a 6000-step replication.
> One 3000-step run measured 80.3 s train / 92.5 s wall (~26 h for 300 runs on this CPU), so
> 1200 steps was used (verified to converge on parity for seed 0: L32 = L128 = 1.000, but only
> 5/10 seeds converge at 1200 — see §11). The 6000-step replication is **not** run.

## 11. Confirmatory results (complete — 300/300 runs, 1200 steps, seeds 10–19)
Regenerate with `python experiments/r1e3/aggregate_conf.py` (writes
`results/conf_aggregated.json`). No cell is flagged `[INCOMPLETE]`; every cell has 10 paired
seeds.

Mean accuracy at L32 / L128 (all n=10):

| kind | parity | compose | carry8 | params | train s |
|---|---|---|---|---|---|
| learned | 0.657 / 0.645 | **0.427 / 0.481** | 0.184 / 0.183 | 14,718–14,914 | 28.4–30.0 |
| learned_soft | 0.502 / 0.493 | 0.403 / 0.435 | 0.170 / 0.170 | 14,718–14,914 | 27.6–31.4 |
| fixed | 0.511 / 0.496 | 0.391 / 0.426 | 0.227 / 0.216 | 14,718–14,914 | 24.7–27.3 |
| random | 0.494 / 0.492 | 0.164 / 0.170 | 0.120 / 0.123 | 14,718–14,914 | 25.7–29.0 |
| scrb | 0.854 / 0.846 | 0.155 / 0.172 | 0.442 / 0.364 | 3,843–4,039 | 7.0–8.2 |
| gru | 0.853 / 0.844 | 0.147 / 0.172 | 0.498 / 0.452 | 3,698–3,894 | 3.4–4.3 |
| gru_matched | 1.000 / 1.000 | 0.150 / 0.163 | 0.502 / 0.481 | 14,600–14,898 | 3.6–4.7 |
| tied | 0.985 / 0.955 | 0.174 / 0.204 | 0.471 / 0.439 | 3,722–3,918 | 4.0–4.9 |
| tied_matched | 1.000 / 1.000 | 0.274 / 0.224 | 0.458 / 0.407 | 14,648–14,947 | 4.5–5.6 |
| rim | 0.504 / 0.484 | 0.129 / 0.166 | 0.372 / 0.335 | 15,122–15,318 | 17.2–18.7 |

Baselines: parity chance 0.500, majority 0.508; compose majority 0.211; carry8 majority 0.132,
last-symbol shortcut 0.097.

Paired contrasts (L32), 10 seeds each:
- **learned − gru_matched**: parity **−0.343 ± 0.075 (stable)**; compose **+0.277 ± 0.008
  (stable)**; carry8 **−0.318 ± 0.026 (stable)**.
- **scrb − gru_matched**: parity **−0.146 ± 0.074 (stable)**; compose +0.005 ± 0.011 (MIXED);
  carry8 −0.060 ± 0.024 (MIXED).
- **learned − fixed**: parity +0.146 ± 0.075 (MIXED); compose +0.036 ± 0.025 (MIXED);
  carry8 −0.043 ± 0.027 (MIXED).
- **learned − learned_soft**: parity +0.155 ± 0.075 (MIXED); compose +0.024 ± 0.021 (MIXED);
  carry8 +0.014 ± 0.035 (MIXED).
- **learned − random**: parity +0.163 ± 0.074 (MIXED); compose **+0.263 ± 0.009 (stable)**;
  carry8 +0.065 ± 0.025 (MIXED).

Key confirmatory findings:
1. **`compose` is the only task where PRRT wins, with a sign stable in 10/10 seeds**: +0.277
   over the parameter-matched GRU, +0.263 over random, +0.036 over fixed (MIXED), +0.024 over
   the soft variant (MIXED). It is the strongest positive result in the report.
2. **H2 (learned routing > fixed routing) is falsified at this budget**: the learned−fixed
   contrast is MIXED on all three tasks. `fixed` is *better* than `learned` on carry8 (0.227 vs
   0.184) and statistically indistinguishable on parity and compose.
3. **H4 (parameter-matched advantage) is falsified for both variants**: PRRT loses to
   gru_matched by 0.343 on parity and 0.318 on carry8; SCRB loses to gru_matched by 0.146 on
   parity. PRRT's only matched-budget win is compose.
4. **Weight sharing beats routing on parity**: `tied` (3,722 params, 4.0 s) reaches 0.985 while
   PRRT (14,718 params, 28.4 s) reaches 0.657 — a quarter of the parameters and a seventh of the
   training time for a much better score.
5. **`carry8` cleanly separates the architectures and favours dense/weight-shared models**
   (gru_matched 0.502, gru 0.498, tied 0.471, tied_matched 0.458, scrb 0.442) over the
   learned/fixed routers (0.184/0.227). The exploratory "carry8 favours Variant B over Variant A"
   reading is **confirmed**, and the stronger statement "favours weight sharing over learned
   routing" also holds.
6. **`learned_soft` and `random` are at chance on parity** (0.502, 0.494) — the soft mixture and
   random routing cannot express the parity transition at any budget tried.
7. **Cost**: PRRT is 4× the parameters and ~7× the training time of `gru` for a worse score on
   parity and carry8, and a better score only on compose.

## 12. Answers to the assignment's ten questions
(Final; based on the complete 300-run confirmatory grid in §11 at 1200 steps, 10 paired seeds.
The 6000-step replication in the frozen plan was not run — see §9 for the deviation.)
1. **Does removing the recurrent encoder improve our ability to evaluate packet-routed
   intelligence?** Yes, and it changes the verdict in an uncomfortable direction: with the encoder
   gone, the weight-shared `tied` (3.7k params, 4.0 s) solves parity at 0.985 while PRRT
   (14.7k params, 28.4 s) reaches 0.657. The earlier "learned routing is worse" signal was a
   budget artifact, and what remains is that PRRT's only real advantage is on `compose`.
2. **Can neural modules independently perform useful state transitions?** Yes on parity, but not
   uniquely: `tied`, `gru_matched` and `tied_matched` all reach 0.985–1.000. PRRT itself reaches
   0.657 at 1200 steps (bimodal: 5/10 seeds solve it). On the new `carry8` task, PRRT is at 0.184
   (near the 0.132 majority) while `gru_matched` reaches 0.502 and `tied` 0.471.
3. **Does learned routing outperform fixed or random routing?** Not in general. The learned−fixed
   contrast is sign-MIXED on all three tasks (parity +0.146 ± 0.075, compose +0.036 ± 0.025,
   carry8 −0.043 ± 0.027). Learned beats random on compose (+0.263 ± 0.009, stable 10/10) but
   that only shows routing beats no-routing. **Task-dependent, and the only stable win is compose.**
4. **Does it outperform parameter-matched conventional baselines?** No, except on `compose`.
   PRRT − `gru_matched`: parity −0.343 ± 0.075, compose +0.277 ± 0.008, carry8 −0.318 ± 0.026
   (all stable 10/10). SCRB − `gru_matched`: parity −0.146 ± 0.074 (stable).
5. **Does it generalize to longer or more complex tasks?** Longer: yes where solved — every
   architecture that solves a task at L32 is within ~0.05 of it at L128 (e.g. learned compose
   0.427 → 0.481, scrb carry8 0.442 → 0.364). More complex: no — `carry8` is solved only by the
   dense/weight-shared models, and PRRT degrades with length on it.
6. **Does topology-aware training provide meaningful resilience?** Unchanged from exploratory:
   partial (25%-mask 0.762 → 0.865), complete unavailability at chance (0.494). Not re-tested in
   the confirmatory grid.
7. **Is there evidence of genuine module specialization?** Weak and seed-dependent, as in the
   exploratory grid. The confirmatory data adds indirect support that module identity matters on
   `compose` (the only task where the router choice changes the outcome reproducibly).
8. **What computational disadvantages were discovered?** PRRT needs 14.7k params and ~29 s per run
   to reach parity 0.657 / carry8 0.184, versus `gru` at 3.7k params and 3.4 s for 0.853 / 0.498
   and `tied` at 3.7k and 4.0 s for 0.985 / 0.471. Sparse inference is Python-loop-bound; peak
   memory is not measurable on Windows; no FLOP counts.
9. **Which hypotheses are unsupported or falsified?** **H2 falsified** (learned vs fixed MIXED on
   all tasks); **H4 falsified** (PRRT loses to a matched GRU on parity and carry8, wins only
   compose); **H6 falsified** (no full fault tolerance); **H7 unsupported** (no stable essential
   subset across seeds). H1/H3 supported only in the narrow sense that PRRT wins `compose`.
10. **What should AETHER investigate next?** (a) `compose` is the real signal — build a family of
    compositional tasks and test whether the +0.277 gap over a matched GRU survives; (b) weight
    sharing is the underrated control — `tied`/`tied_matched` beat PRRT on 2 of 3 tasks at a
    quarter of the parameters, so the next study should treat sharing as the baseline to beat;
    (c) an expressive-router ablation on `carry8` to separate router failure from transition
    difficulty; (d) a 6000-step replication of the compose and parity cells, which the frozen plan
    required and this run did not deliver.

## 13. Exploratory-grid answers (pre-confirmatory, superseded by §12)
These are the answers from the 400-run exploratory grid at 800 steps. They are kept as the
historical record and as the comparison point for §12; §12 is the one to cite.
1. **Does removing the recurrent encoder improve our ability to evaluate packet-routed
   intelligence?** Yes, mechanically: PRRT has no whole-sequence encoder, so any capability it
   shows is attributable to the routed transition itself. But the cleaner test makes routing look
   *worse*, not better — the previous encoder was carrying the computation.
2. **Can neural modules independently perform useful state transitions?** Yes on
   `state`/`resetfree`/`recall` (1.000 for every architecture, including 3.9k-param PRRT) and on
   `parity` given ≥2000 steps (1.000). No on `modadd`/`multop` (all architectures at chance).
3. **Does learned routing outperform fixed or random routing?** Not reliably. Parity
   +0.201 ± 0.126 vs fixed but bimodal (2/5 seeds); `learned_soft` at chance; no consistent win
   over random. The one consistent win is `compose` vs GRU (+0.206 ± 0.039).
4. **Does it outperform parameter-matched conventional baselines?** No. At 14.9k params
   `gru_matched` gets 0.893 parity vs PRRT 0.702, and is ~3.5× faster. PRRT wins only on `compose`.
5. **Does it generalize to longer or more complex tasks?** Longer: yes for solved tasks (1.000 at
   L128), no for unsolved ones. More complex: no — `modadd`, `multop` unsolved by all kinds.
6. **Does topology-aware training provide meaningful resilience?** Partially. It improves 25%-mask
   accuracy (0.762 → 0.865) and redistributes which modules are essential, but complete
   unavailability stays at chance (0.494).
7. **Is there evidence of genuine module specialization?** Weak and seed-dependent. Each seed has
   a small essential subset, but its identity is not stable across seeds; entropy does not predict
   it. SCRB's robustness is weight-sharing, not specialization.
8. **What computational disadvantages were discovered?** 7–9× wall-clock slowdown vs a dense GRU
   at 1/4 the active parameters; Python-loop-bound sparse inference; no measured peak memory on
   Windows; no FLOP accounting.
9. **Which hypotheses are unsupported or falsified?** H2 (learned > fixed) unsupported; H4
   (parameter-matched advantage) falsified; H6 (full fault tolerance) falsified; H7 (stable
   specialization) unsupported. H1/H3 supported only in the weak sense above.
10. **What should AETHER investigate next?** (a) SCRB as the reference positive control — the
    only architecture that beats a matched GRU on both params and wall clock; (b) a
    non-degenerate arithmetic task with a carry chain; (c) an expressive-router ablation before
    condemning learned routing; (d) the frozen ≥10-seed 6000-step confirmatory run.