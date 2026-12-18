# Gate A validation record (2026-12-07)

- Branch: `research/deepseek-aether-001`
- Base commit: `5aa0874ba62c1b277e8a7f2f8df9ca5644850b6f`
- Budget: R0 (engineering readiness only). **No Stage C or confirmatory training was executed.**

## Deterministic routing fix

`experiments/r1e4/src/models.py` (`PRRT._route`, forward call site): deterministic routing now
uses the actual integer token ID at the current position — `token_id=x[:, t]` — with nominal
route `(token_id*(h+1) + t*hops + h) % m`. Previously the float embedding coordinate
(`token[:, 0]`) was passed where an index was required and crashed in the skip-unavailable
gather. Probe (width=4, modules=4, hops=1, `x=[[1,2,3,4],[1,5,6,7],[2,2,3,4]]`): step-0 routes
`[1,1,2]` = `x[:,0] % 4`; perturbing embeddings by +10 preserves all routes. Regression test:
`test_deterministic_route_uses_current_token_id_not_embedding`.

## Checkpoint / resume equivalence

`experiments/r1e4/src/runner.py`: `save_checkpoint` now persists `data_generator_state`
(independent training generator) and `python_rng_state`; `load_checkpoint` restores them when
the caller supplies the objects. Demonstrated bitwise: GRU `perm_s3`, 12 steps, width 16,
interrupt at step 5 and resume vs uninterrupted — parameters bitwise equal, final loss
`1.0850841999053955` both, eval accuracy `0.3271484375` both. Regression tests:
`test_checkpoint_persists_independent_data_generator`,
`test_interrupted_training_matches_uninterrupted_bitwise`.

## Training pipeline

New `experiments/r1e4/src/train.py`: `make_config` (canonical runner config), seeded model
build, cyclic-length curriculum `length(step) = 4 + (step % 5)`, disjoint training/evaluation
generators (`seed+10000` / `seed+90000`), `evaluate`, `train_run` recording through
`runner.run_one` / `ResultStore` (canonical config-hash identity, atomic writes),
`overfit_check`, and a CLI. Smoke GRU 5 steps: accuracy `0.3330078125`. Tiny-batch overfit
gate (fixed 8-example batch, length 4, 300 steps): GRU `perm_s3` loss `1.2437 → 0.00129`,
final accuracy 1.0; `learned_soft_soft` also reaches 1.0. Resource accounting records
`train_seconds`, parameters, analytical accounting (kept separate from measured latency),
latency samples, process memory (`null` if unsupported — never faked), and state-dict bytes.

## Tests

Baseline at `5aa0874`: **36/36**. After Gate A: **41/41** (36 preserved + 5 new: 1 routing,
1 checkpoint persistence, 3 pipeline incl. bitwise resume).
Command: `py -3 -m unittest discover -s experiments/r1e4/tests -v` → `Ran 41 tests … OK`.

## Stage-B audit (n=2000/split, length 8, seed 91000)

Machine-readable record: `stage-b-audit-v1.json` (this folder). Rule: reject if any
order-independent shortcut ≥ 0.95 or within 0.02 of the exact solver.

| Task | Shuffled agreement | Best order-indep. shortcut | Majority | Decision |
|---|---:|---:|---:|---|
| perm_s3 | 0.3415 | 0.3385 | 0.3235 | accepted |
| registers2 | 0.1395 | 0.2220 | 0.1505 | accepted |
| program | 0.1295 | 0.1940 | 0.1590 | accepted |
| context | 0.4150 | 0.2935 | 0.2730 | accepted |
| routing | 0.1275 | 0.0700 | 0.0660 | accepted |
| carry_chain | 0.6640 | 0.7545 | 0.5125 | accepted — FLAGGED |
| add_width | 0.4255 | 0.4995 | 0.3835 | accepted |
| modarith | 0.2070 | 0.3110 | 0.2560 | accepted |
| multistep_arith | 0.1385 | 0.2190 | 0.1605 | accepted |
| graph_walk | 0.3730 | 0.3005 | 0.2535 | accepted |

Reconciliation: HANDOFF.md Stage-B table previously rejected perm_s3 (majority 38.3%,
bag 32.4%) and carry_chain (majority 52.0%, bag 70.3%) on an unstated threshold. Under the
frozen EXPERIMENT-PLAN rule (>=0.95 or within 2pp of exact solver), perm_s3 shortcuts are all
~0.32-0.34 and shuffled-label agreement is 0.3415 — the task IS genuinely order-sensitive
(shuffling destroys the label) and no order-independent predictor approaches the exact
solver; it is therefore ACCEPTED as an order-sensitive probe, correcting the HANDOFF table.
carry_chain: last-token shortcut 0.7545 and shuffled agreement 0.664 — order matters strongly
but a single-token shortcut captures 75%; it does not meet the >=0.95/within-2pp rejection
rule, so it is ACCEPTED by the frozen rule but FLAGGED: results on carry_chain must be
reported alongside the 0.7545 last-token baseline and it should not be a primary
order-sensitivity probe.

## Registry

`EXPERIMENT-REGISTRY.json`: 300 `conf_*` runs + aggregate changed `confirmatory: true → false`
(originals record `"status": "exploratory"`); task/seed/architecture/steps populated from
originals where present; X001 exp/task/seed populated from git-object records. All 959
SHA-256 verified before and after. See `REGISTRY-CORRECTIONS.md`.

## Screening protocol (frozen, NOT executed)

`stage-c-screening-v1.json`: 8 architectures × 3 tasks (`registers2`, `routing`, `perm_s3`)
× 3 seeds, 400 steps — 72 runs proposed. **Not executed in Gate A.** Requires explicit
lead-researcher approval.

## Evidence archive

`AETHER-experimental-evidence.zip` was not present on this host at Gate A execution (searched
Desktop/Downloads/Documents/Music/Pictures, depth 4); no records reconstructed. Integration
pending owner supply.
