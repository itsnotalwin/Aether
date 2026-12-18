# AETHER-M005 — Frozen Protocol (pre-training freeze, 2026-12-11)

This document freezes the M005 experiment **before substantive training**
(benchmark + short implementation smoke probes are engineering, not evidence).
Amendments after freeze are recorded as addenda below; protocol constants in
`config.json` + `src/procedural_m005.py` are the machine-readable source of
truth. Test seeds are never used for training, curriculum, or selection
decisions.

## 1. Starting point (verified)

- Base commit: `14ac5965e8864b739f5cdd60d3d14006f9d63b7c` (M004 close-out).
- Branch: `research/aether-micro-005`; directory `models/aether-micro-005/`.
- Parents (M004 condition-B final-budget checkpoints, hashes verified
  2026-12-11 before any training code ran against them):

  | seed | weights SHA-256 |
  |---|---|
  | 0 | `998e9d5d91e0a1825642166aa6cc26ca973c1e227b2fe877b2c76c2d062e0295` |
  | 1 | `52aaabb81ea13367aabf772ed122b033d2d16cbc90c63471474d553c64d7ddc0` |

- Architecture unchanged: 333,312-parameter hybrid, 128-byte context, tied
  byte head, EOA = byte `0x00` inside the existing vocabulary.

## 2. M004 corrections (documented, historical evidence untouched)

Recorded in full in `M004_ADDENDUM.md`. Summary:

1. **Wall-clock budget exceeded in M004.** The frozen cap (4,788 s) was
   estimated from a step-throughput benchmark, but actual runs took
   ~2,132 s per 20M trajectory (9,380 B/s vs benchmarked ~37,600 B/s) because
   the benchmark did not charge periodic validation, milestone checkpoint
   saves, or JSONL provenance overhead. Six trajectories overran the cap.
   M005 correction: the benchmark charges the whole end-to-end path and the
   trainer enforces the cap (see §7).
2. **Condition B seed 0 exceeded the 5% BPB-degradation criterion** relative
   to natural-only continuation. M005 reports per-seed BPB against its own
   non-EOA/original cell explicitly instead of burying the breach.
3. **Fixed-length retrieval uses the oracle answer length.** M004's headline
   retrieval numbers are fixed-length (M003-compatible). They must not be
   read as independently generated question answering. M005's success notion
   for QA is free-length: generate until EOA without the true length, and
   report termination and correctness separately and jointly.

## 3. Factorial design

2 (diversity: original vs diversified) × 2 (EOA: no vs yes) × 2 parents = 8
trajectories, 5M additional processed bytes each (1,220 steps × 4,096 B),
40M aggregate. Ratio 0.15 procedural windows, answer weight 20×, batch 32,
context 128, identical everywhere.

| cond | diversity | EOA | procedural source |
|---|---|---|---|
| A | original | no | `procedural_m003_frozen.py` train split verbatim |
| B | diversified | no | `procedural_m005.py` diversified TRAIN families, no EOA |
| C | original | yes | A windows + EOA inserted after each answer |
| D | diversified | yes | B windows + EOA inserted after each answer |

**Paired seeds.** Natural seed = `950000 + parent*1000`, mixture seed =
natural + 100 (identical across A–D within a parent). Procedural seeds:
original `970000 + parent*1000`, diversified `980000 + parent*1000` (identical
across the EOA factor within a diversity level; EOA insertion is a
deterministic function of the drawn window, so C/D streams stay aligned with
A/B). Epoch-rollover natural seeds derive from the paired seed. This isolates
the two factors: B−A = diversity, C−A = EOA on original, D−B = EOA on
diversified, interaction = (D−C)−(B−A).

**EOA accounting.** EOA bytes replace padding; windows stay 129 bytes, so
processed-byte budgets are identical across conditions. EOA conditions add
exactly one supervised (20×-weighted) position per answer span. Per-trajectory
`eoa_supervised_positions` are counted and reported (`RESOURCE_ACCOUNTING.md`).

**Diversified training families** (`procedural_m005.py`, TRAIN): the four M003
templates, held-in `kv_arrow`/`kv_verbose`, `copy_numbered`, passage QA,
dialogue QA, JSON-like records, table-like records, reordered/competing
combinations, and a simple compositional two-hop family. Entire template
families are held out of training and appear only in evaluation:
`json_compact` and `table_pipe` wording variants, the `dialogue_human`
wording, a `passage_where` variant family, and combination factors
(3 pairs × long distance × longer values × held-out wording). Held-out
**structural** combinations are likewise evaluation-only. Every window fits
129 bytes; over-length episodes are rejected and counted.

## 4. Optimizer (identical across trajectories)

Fresh AdamW, LR 0.00075 (¼ of M003, ½ of M004 continuation), wd 0.01,
betas (0.9, 0.999), eps 1e-8, cosine with 5% warmup and 10% floor,
grad-clip 1.0, 4 threads. LR is a pure function of (step, total), so resume
is exact. These are new continuation stages, not resumes of any prior
schedule.

## 5. Data

Natural: the frozen M004 manifest splits, byte-identical
(`data/manifest.json`, SHA-256 recorded in `config.json` freeze notes and
verified at freeze). 305 train docs (17 Gutenberg + 288 Simple Wikipedia,
CC BY-SA 4.0), 40 validation, 40 test. Bounded-memory streaming over local
caches (M005 → M004 → M003 → M002 resolution); no network in training paths.
Validation/test documents never enter training. Procedural data is generated
dynamically; no large permanent datasets.

Split leakage control: training template families ⊂ evaluation template
families is forbidden by construction (held-out families exist only in the
eval generator); selection/test eval seeds are disjoint from training seeds
and from M004 selection/test floors.

## 6. Evaluation

Parents first (step 0), then every trajectory at +1M (244), +2.5M (610),
+5M (1,220) on the **selection** protocol (seeds 7,000,001+, 256 items/split).
Final **test** protocol (seeds 6,000,001+, 256 items/split) runs only after
selection is frozen, on: both parents, all 8 final checkpoints, and the
M004-selected winner (= parent seed 1, already the step-0 row — recorded as
such, not re-run under a different name).

Splits (16): `in_distribution, unseen_values, unseen_keys,
unseen_formatting, distance, longer_answers, competing, combinations,
combined_ood, counterfactual, compositional, missing_information,
passage_qa, dialogue_qa, json_qa, table_qa`. Each isolates one factor from
`in_distribution` except `combined_ood` (all factors) and `counterfactual`
(paired same-length replacement; both-answer correctness).

Modes: fixed-length (oracle length — historical comparability only) and
free-length (no oracle length; EOA-or-32B cap). Missing-information items are
scored as correct iff the model immediately emits EOA (empty answer) — the
"not present" response is an empty terminated answer; this is the only
degenerate-but-principled termination behaviour available at byte level and
is documented as such in the report.

Also: validation/test BPB + accuracy, context sweep (9/16/32/64/128),
verbatim generation (repetition, UTF-8 validity, inference speed).

## 7. Resources (R0, enforced)

Local CPU only, zero paid compute. `scripts/benchmark_m005.py` measures the
end-to-end path (train steps + periodic validation + milestone saves +
provenance + JSONL) on the conservative (procedural-heavy) path and freezes
`wall_clock_cap_seconds = 1.5 × conservative estimate` in `config.json`
before substantive training. The trainer checks elapsed wall time each step:
on breach it stops, preserves partial evidence, and records
`status=wall_clock_cap_exceeded`. Cumulative wall seconds persist across
resumes (progress record), so the cap cannot be reset by restarting.
Exact-resume checkpoints (model+optimizer+RNG+mixture cursor, identity-
validated) make interruption safe; a completed trajectory refuses to
restart; a partial one resumes at its checkpoint step with a resume marker
in the metrics log — completed steps are never duplicated or silently
restarted.

PR #6 (GitHub Actions/Codespaces preparation) was inspected at freeze: it is
an engineering-preparation branch; M005 uses local CPU for training and does
not merge PR #6 or enable paid services. Any Actions use is bounded smoke
testing only and is not relied on for evidence.

## 8. Selection rule (frozen, validation evidence only)

Ranking key over the 8 × {+1M, +2.5M, +5M} continuation checkpoints
(parents are references, not candidates):

1. `in_distribution` selection `fixed_exact_rate` (mean over candidates is
   per-checkpoint; both parents' conditions compete as their own runs),
2. `unseen_formatting` + `combinations` fixed exact (sum),
3. `combined_ood` fixed exact,
4. `counterfactual` both-answer fixed exact,
5. if the condition supervises EOA: `in_distribution` free
   terminated-and-exact; otherwise 0 (tiebreak only, never primary),
6. validation BPB (lower better),
7. earlier milestone (less training) wins exact ties.

Test seeds play no role. The winner is written to `selection.json` with the
full ranked table before any test run.

## 9. Targets (frozen, brief §7)

BPB ≤ 2.40 · familiar fixed exact ≥ 80% · unseen formatting ≥ 50% ·
unseen combinations ≥ 40% · combined OOD ≥ 20% · free termination ≥ 95% ·
free terminated-and-exact ≥ 70% — on test, per-seed and mean ± 95% CI.
Misses are reported with factor attribution; no budget escalation to chase
targets.

## 10. Deliverables & integrity

`CONTEXT.md`, `PROTOCOL.md`, `HYPOTHESES.md`, `config.json`, parent manifest,
training/eval/benchmark/selection/package scripts, regression tests, data
provenance, raw metrics/evals, `selection.json`, `RESOURCE_ACCOUNTING.md`,
`M004_ADDENDUM.md`, `report/M005_REPORT.md`, private owner package. Trained
weights stay private (git-ignored); every generated answer comes from learned
weights — no parsing, lookup, or symbolic solvers anywhere in training or
evaluation harnesses (the harness only frames prompts and reads model bytes).

## Amendments

- (none yet — freeze 2026-12-11, pre-training)
