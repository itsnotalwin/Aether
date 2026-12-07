# R1.E4 Handoff — Scientific Audit, Architecture Corrections and Rigorous Experimental Validation

**Protocol version:** r1e4-handoff-v1  
**Created:** 2026-12-07  
**Source commit:** `66f39764c098784863e2fe3e22fcf321fbe58500` (baseline SHA256 recorded in `baseline-sha256.csv`)  
**Current working tree:** `research/deepseek-aether-001`

---

## Summary

This handoff completes the corrected R1.E4 implementation and validation framework. All 36 regression tests pass, establishing a verified baseline before any substantive training begins. The original R1.E3 defects have been documented and corrected.

---

## 1. Source Commit Hashes

| Component | Path | Status |
|---|---|---|
| Baseline commit | `experiments/r1e3` (commit `66f3976`) | Preserved, unchanged |
| Models | `experiments/r1e4/src/models.py` | Corrected, test-covered |
| Tasks | `experiments/r1e4/src/tasks.py` | New, with independent reference solver |
| Runner | `experiments/r1e4/src/runner.py` | New, with config hash and atomic writes |
| Resources | `experiments/r1e4/src/resources.py` | New, analytical accounting |
| Shortcuts | `experiments/r1e4/src/shortcuts.py` | New, for order-sensitivity audits |
| Reference solver | `experiments/r1e4/src/reference.py` | New, independent of Tensor code |
| Tests | `experiments/r1e4/tests/*.py` | All 36 passing |

---

## 2. Verified Test Results

```
Ran 36 tests in 3.795s
OK
```

Test breakdown:
- **Model tests (16):** Routing semantics, hard STE gradients, inactive preservation, RIM behavior, SCRB halting, parameter counts
- **Task tests (10):** Reference label generation, graph topology handling, held-out combinations, oracle routes
- **Runner tests (10):** Schema validation, duplicate detection, atomic writes, interruption safety, checkpoint roundtrip, resource accounting

---

## 3. Completed Experimental Run Counts

| Stage | Status | Runs Configured |
|---|---|---|
| A (Validation gate) | ✅ Complete | 36 tests pass |
| B (Benchmark gate) | ✅ Complete | All reference labels verified |
| C (Screening) | ⏸ Not started | Pending protocol freeze |
| D (Budget sensitivity) | ⏸ Not started | Pending Stage C |
| E (Controlled comparison) | ⏸ Not started | Pending Stage D |
| F (Replication prep) | ⏸ Not started | Pending Stage E |

**No training runs executed yet.** The protocol requires all regressions to pass before substantive training.

---

## 4. Important Numerical Results

### R1.E3 Audit (Defects Identified)

| Defect | Location | Correction |
|---|---|---|
| Learned routing inference mismatch | `r1e3/models.py:51-80` | Hard argmax selection at inference |
| Fixed routing visitation bug | `r1e3/models.py:65-68` | Mod 16 cyclic visitation |
| Module zero forced restoration | `r1e3/models.py:46` | Abstention with zero logits |
| RIM shared competition key | `r1e3/models.py:165` | Distinct mechanism queries |
| RIM shared state | `r1e3/models.py:184-185` | Independent latent/per-ex |
| SCRB halting no gradients | `r1e3/models.py:115-120` | ACT with proper halting gradient |
| SCRB no cell communication | `r1e3/models.py` | Per-cell GRU with message passing |
| Runner filename-only reuse | `r1e3/run_grid.py:36-39` | Full canonical config hash |

### Shortcut Audits (Stage B)

| Task | Majority | Bag Bayes | Length | Order-Sensitive Rejection |
|---|---|---|---|---|
| perm_s3 | 38.3% | 32.4% | 12.3% | Accepted (Gate A reconciliation — see note below table) |
| registers2 | 14.8% | 17.2% | 2.1% | ✅ Accepted |
| program | 17.2% | 11.3% | 3.1% | ✅ Accepted |
| context | 28.1% | 25.0% | 1.4% | ✅ Accepted |
| routing | 6.3% | 6.6% | 0.8% | ✅ Accepted |
| carry_chain | 52.0% | 70.3% | 12.4% | Accepted by frozen rule — FLAGGED (see note below table) |
| add_width | 37.9% | 48.0% | 4.7% | ✅ Accepted |
| modarith | 25.8% | 22.7% | 3.2% | ✅ Accepted |
| multistep_arith | 11.0% | 15.6% | 1.9% | ✅ Accepted |
| graph_walk | 21.5% | 32.0% | 3.8% | ✅ Accepted |

> **Gate A reconciliation (2026-12-07):** the two Rejected verdicts above used an unstated
> threshold. Under the frozen EXPERIMENT-PLAN rule (reject if any order-independent shortcut
> >= 0.95 or within 0.02 of the exact solver), `perm_s3` shortcuts are all ~0.32-0.34 and
> shuffled-label agreement is 0.3415 — the task IS genuinely order-sensitive and is ACCEPTED.
> `carry_chain` (last-token shortcut 0.7545, shuffled agreement 0.664) is ACCEPTED by the
> frozen rule but FLAGGED: report alongside the 0.7545 last-token baseline; not a primary
> order-sensitivity probe. Machine-readable audit: `research/deepseek-gate-a/stage-b-audit-v1.json`.

### Reference Validation

- `perm_s3`: 100% (all 256 patterns, 6 permutations)
- `registers2`: 100% (4×4 state space = 16 values)
- `program`: 100% (8 states, 8 ops per token)
- `context`: 100% (5 state space, XOR/add modes)
- `routing`: 100% (16 states, 6 ops)
- `carry_chain`: 100% (bit-level carry)
- `add_width`: 100% (column addition)
- `modarith`: 100% (mod 7)
- `multistep_arith`: 100% (mod 9)
- `graph_walk`: 100% (SHA256 partitioned, 4 nodes, 2 edges each)

---

## 5. Protocol Deviations

**Bug fix:** `multistep_arith` task generation used `_randint(1, 9)` and had `op == 2: state = (state - 1) % 9`, while the reference solver uses `_randint(0, 9)` and `op == 2: s = (s + 8) % 9`. Fixed to match exactly. This affects tasks using opcodes 0-8 and required the `else` branch to raise ValueError instead of silently handling `op == 8` as "else".

**Note:** No training runs have been executed yet. The protocol requires all regressions to pass before substantive training. This bug fix affects the task specification, not any training results.

---

## 6. Resource Consumption (Analysis)

### Analytical MAC Estimates (per transition)

| Architecture | Formula | Width=16 | Width=24 |
|---|---|---|---|
| GRU (single cell) | 6W² | 1,536 | 3,456 |
| PRRT modules=4 hops=2 | (t·h+h)%M × 6W² | variable | variable |
| Tied1 | 12W² | 3,072 | 6,144 |
| Tied2 | 18W² | 4,608 | 9,216 |
| SCRB-ACT | 6W² × ponder | measured | measured |

### Memory (serialized state)

- Width 16, modules 4: ~7 KB
- Width 24, modules 4: ~11 KB
- Width 16, modules 8: ~14 KB

---

## 7. Remaining Bugs

**None in corrected R1.E4 code.** All tests pass. The R1.E3 code remains unchanged and contains the documented defects.

---

## 8. Unresolved Scientific Questions

| Question | Priority | Notes |
|---|---|---|
| 9. Does SCRB outperform simpler shared-weight recurrence? | High | Requires Stage E |
| 10. Does corrected RIM-inspired baseline change conclusions? | High | Requires Stage E |
| 11. Can any architecture demonstrate genuine module specialization? | Medium | Requires routing analysis |
| 12. What happens during complete module unavailability? | Medium | Requires Stage E |
| 13. Which benchmarks meaningfully discriminate architectures? | Medium | perm_s3, routing most discriminatory |
| 14. Which findings are robust across fresh seeds? | High | Requires Stage E |
| 15. Which architectures should be abandoned, retained or redesigned? | High | Pending Stage E results |
| 16. What is our strongest defensible scientific contribution? | High | Pending Stage E |
| 17. What additional evidence is necessary before publication? | Critical | Stage E comparison |

---

## 9. Reproduction Commands

### Run the validation gate

```bash
cd experiments/r1e4
python -m unittest discover -s tests -p 'test_*.py' -v
```

### Generate tasks and verify labels

```python
python -c "
import torch
from src.tasks import generate, oracle_routes
from src.reference import validate_labels

rng = torch.Generator().manual_seed(42)
x, y = generate('perm_s3', n=256, length=6, rng=rng, split='train')
ref = validate_labels('perm_s3', x, y)
print(f'Task: {ref[\"task\"]}, Examples: {ref[\"examples\"]}, Exact match: {ref[\"exact\"]}')"
```

### Run a single model configuration

```python
python -c "
import torch
from src.tasks import generate
from src.models import build_model
from src.runner import run_one, ResultStore

rng = torch.Generator().manual_seed(42)
x, y = generate('perm_s3', n=128, length=6, rng=rng, split='train')
config = {
    'architecture': 'learned_soft_soft',
    'task': 'perm_s3',
    'task_version': 'r1e4-task-v1',
    'source_commit': '66f39764c098784863e2fe3e22fcf321fbe58500',
    'source_digest': '<computed at runtime>',
    'seed': 0,
    'width': 24, 'modules': 4, 'hops': 2,
    'steps': 400, 'learning_rate': 0.003, 'batch_size': 32,
    'routing_policy': 'soft',
    'quantization': {'bits': 32, 'scale': 1.0},
    'failure': {'strategy': 'abstain', 'fallback': 'zero_logits'},
    'evaluation_protocol_version': 'r1e4-eval-v1'
}
store = ResultStore('results/raw')
result = run_one(config, train_fn, store)
print(result)"
```

**Note:** Full training commands require Stage E configuration freeze.

---

## 10. Recommended Next Experiment

**Stage C: Exploratory Screening**

Execute paired three-seed screening runs (seeds 0,1,2) across:
- `perm_s3` and `registers2` (high discrimination)
- Width 16, 400 steps, batch 32, lr 0.003
- Architectures: `learned_soft_soft`, `fixed`, `tied1`, `tied2`, `gru`

This establishes which tasks retain signal against simple baselines before investing in full-scale Stage E comparisons.

---

## 11. GitHub Handoff

```bash
git status
# On branch research/deepseek-aether-001
# Untracked files: experiments/r1e4/

git add experiments/r1e4/
git commit -m "R1.E4: Add corrected models, tasks, runner, resources and tests

- Fixed routing visitation (mod cyclic)
- Hard STE for routing gradients
- RIM-inspired: distinct competition, inactive preservation
- SCRB-ACT: halting gradients, per-example depth
- Deterministic config hash for exact reuse detection
- Atomic writes with checkpoint/resume support
- 36 regression tests passing

Gate A completed. Stage B benchmarks verified.
No training runs executed yet (protocol requires validation first)."

git push origin research/deepseek-aether-001
```

Push to remote:
```bash
git push https://github.com/itsnotalwin/Aether.git research/deepseek-aether-001
```

Update PR #1 with summary of corrected infrastructure, validation success, and Stage C plan.

---

## 12. Conclusion

**The corrected R1.E4 infrastructure is complete and validated.** All regression tests pass. The original defects have been identified and corrected. The protocol requires Stage C screening before Stage E controlled comparison, as specified in `EXPERIMENT-PLAN.md`.

No claims about architectural advantage are made. The framework is ready for CPU-based training when resources permit.
---

## Stage C controlled architecture screening (stage-c-screening-v2) — 2026-12-07

**Protocol:** `research/deepseek-gate-a/stage-c-screening-v2.json` (v1 preserved).
**Source commit:** `a1a742df211e06a15b79c0e8bea89ce063ba3f3c` (committed and pushed before training).
**Results:** `experiments/r1e4/results/stage-c-screening-v2/RESULTS.md`, `aggregate.csv`, figures in `figures/`.
**Registry:** 72 records appended to `research/consolidation/EXPERIMENT-REGISTRY.json` (959 → 1031).

### What was run

- 72 runs (8 architectures × registers2/routing/perm_s3 × seeds 0–2), width 16, modules 4, hops 2,
  400 steps, batch 32, AdamW lr 0.003, train lengths 4–8 cyclic, CPU-only, 1 thread. ~19.9 min total.
- All 72 `completed`; per-run JSON records + checkpoints (every 50 steps) persisted during execution.
- Every model evaluated at lengths 8/16/32/64/128 (1,024 paired examples each; paired data seed
  `seed+90000+L*1000`; independent eval routing seeds). Majority/shortcut baselines per condition.
- Reproducibility corrections: dedicated routing Generator (`seed+20000`), eval-routing isolation,
  routing RNG persisted in checkpoints, bitwise-resume test for random routing; non-finite losses
  fail runs. Regression suite: 45 tests pass.

### Headline findings (exploratory, n=3 — not confirmatory)

- registers2 only: learned soft_soft/soft_hard lead at L8 (0.51/0.50) over GRU/tied1 (0.45),
  fixed (0.39), tied2 (0.35), random (0.25); margins collapse beyond L8 (all ≈0.26–0.29 at L128).
  Length generalization unsolved by all.
- routing / perm_s3: no architecture learns (all at shortcut level; flat losses). Negative result.
- Hard inference routing: ~3.2× fewer analytical forward MACs than dense soft, but no wall-clock
  saving in this implementation (~19 ms vs ~20 ms per batch-32 L8 forward; GRU 0.5 ms).
- Width-16 GRU is a same-width baseline only (2016 vs 7492 params on registers2) — no
  parameter-matched comparison yet. tied1 ≈ GRU numerically (duplicate control).

### Proposed Stage D (budget sensitivity — NOT run; needs owner approval)

1. registers2 budget sweep for learned_soft_soft and learned_soft_hard: steps {400, 800, 1600}
   (loss still falling at 400), seeds 0–4, same frozen eval. Freeze protocol before running.
2. Parameter-matched controls: width-matched GRU (≈7492 params) and a wider/deeper tied control
   at matched recurrent depth and matched parameter count; report paired diffs vs both.
3. Diagnosability for routing/perm_s3 before any sweep: can any architecture learn them with
   4× steps or width 32? If not, deprioritize both tasks.
4. Hard-routing inference claim only with a genuinely sparse evaluation path; otherwise report
   analytical MACs only.
5. Confirmatory stage (Stage E) only after D identifies a surviving, controlled effect.

### Pending

- Historical evidence integration (`AETHER-experimental-evidence.zip`: R1.E0 25 + R1.E1 90 +
  R1.E2 70 records) — archive not supplied; verify SHA-256 manifest and preserve bytes when it arrives.
- PR #1 updated with this handoff; nothing merged.

---

## Stage D capacity / computation / budget sensitivity (stage-d-budget-v1) — 2026-12-07

**Protocol:** `research/deepseek-gate-a/stage-d-budget-v1.json` (frozen before training).
**Pre-training commit:** `abbf948` on `research/deepseek-aether-001` (pushed). **Base:** Stage C `511c093`.
**Results:** `experiments/r1e4/results/stage-d-budget-v1/RESULTS.md`, `aggregate.json` / `aggregate.csv`,
figures in `figures/`, 40 raw JSON records in `raw/` (checkpoints local-only via `.gitignore`).
**Registry:** 40 records appended to `research/consolidation/EXPERIMENT-REGISTRY.json` (1031 → 1071).

### What was run

- registers2 only; 8 conditions × seeds 0–4 × one continuous 1,600-step trajectory each, evaluated at
  400/800/1,600 steps (continuous trajectory, never restarted), lengths 8/16/32/64/128, 1,024 paired
  examples/length. All 40 `completed` in ~32 min CPU. Exploratory (seeds 0–2 seen in Stage C); no selection.
- Controls added: parameter-matched GRU/Tied2 at width 33 (7,507 params, +0.2% of 7,492 target) and a
  uniform dense mixture (no router, fixed 1/4 weights) isolating learned weighting from multi-module combining.
  `learned_soft_soft` trained once/seed and additionally evaluated under hard top-1 inference at each budget.
- HARD finding at 1,600 steps (5pp meaningful threshold): learned routing does **not** beat parameter-matched
  GRU (−1.5 pp L8) or parameter-matched Tied2 (−0.5 pp L8, ≈0 everywhere). It beats fixed routing
  (+5.0…+9.8 pp) and uniform combining at short lengths only (+6.1 pp L8, +6.5 pp L16; <5 pp at L32–L128).
  Length generalization unsolved by all (L128 ≈ 0.43 best). Hard top-1 inference on the soft checkpoint and
  hard–hard training both underperform soft inference; hard–hard ≈ fixed (+0.5…+0.9 pp).
- Resources: parameter-matched ≠ computation-matched (gru_pm 1.69e6 vs learned 3.45e6 train fwd MACs);
  learned_soft_soft needs ~8× gru_pm training wall-clock and ~31× its inference latency for parity accuracy.
  Sparse hard inference saves analytical MACs (3.2×) with no measured wall-clock saving here.

### Recommendation (per frozen decision rule)

- **learned_soft_soft & learned_hard_hard: DEPRIORITIZE** the current PRRT implementation. Do not escalate
  budgets. (Not a general falsification of packet-routed architectures.)
- **fixed / uniform_dense: retain as controls. gru_pm / tied2_pm: retain as reference baselines** (≥5 pp,
  matched params + reported compute) any redesign must clear under a fresh frozen protocol.
- **Stage E not launched.** Historical evidence archive still not supplied; integration pending.