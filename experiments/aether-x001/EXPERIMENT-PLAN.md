# AETHER-X001 — experimental plan (frozen before substantive runs)

**Version:** 1.0, 2026-12-07. **Author:** lead agent. **Branch:** `research/aether-x-001`.
**Scope:** exploratory, 5 seeds, CPU-only, R0. Not a preregistered confirmatory study.

## 1. Question

Can independently trained neural modules perform multi-step computation through a compact
latent interface without global retraining, and what does interoperability cost in
alignment data, payload bytes, and accuracy?

We test seven falsifiable hypotheses (H1–H7, `HYPOTHESES.md`). The primary comparison is
**X3 (independent modules + shared frozen codebook)** against **X1 (joint end-to-end)** and
**X2 (independent modules + private codebooks)** on identical tasks, programs, and budgets.

## 2. Task families (exact, finite, procedurally generated)

All tasks are deterministic bijections on a finite state space; labels come from an
independently implemented exact solver. Program = list of operation ids; execution is
`s_{t+1} = P_{op_t}(s_t)`. No symbolic state is passed between neural modules.

| id | states | ops | definition |
|---|---|---|---|
| `perm32` | 32 | 8 | Uniform random permutations, distinct, non-identity, pairwise noncommuting, generated from fixed seed 20261207. |
| `affine32` | 32 | 8 | `s -> (a*s+b) mod 32`, `a` odd, `b` in 0..31; distinct, noncommuting. Algebraically structured. |
| `cond32` | 32 | 8 | Block rotations / parity swaps / block reversals, each verified bijective, distinct, noncommuting. Context-dependent piecewise maps. |
| `reg64` | 64 | 8 | Two 3-bit registers `(a,b)`; inc/dec a, inc/dec b, swap, `a+=b`, `b+=a`, rotate `(a,b)->(b,a+1)`; verified bijective and noncommuting. |

Validation for every task: each op is a bijection; ops are distinct; at least one pair
satisfies `P_i(P_j(s)) != P_j(P_i(s))`; reversing a random program changes the answer on
>= 95% of programs at length >= 4. The solver is cross-checked by two implementations
(direct function composition and permutation-matrix composition).

**Generalization axes.** Test programs are generated from a held-out seed and are disjoint
from training programs; for length >= 4 essentially all compositions are unseen. Separately,
the `coverage` condition trains modules on a subset of states (8/16/24 of 32) and evaluates
on held-out states, which isolates generalization to unseen *states* from unseen
*compositions*.

## 3. Systems

| id | description | codec | training |
|---|---|---|---|
| `ref` | exact symbolic solver | n/a | none (upper bound / label check) |
| `joint8` | X1: shared learned codebook, per-op MLP cores, end-to-end through 8 hops | learned | global backprop, final-state CE |
| `joint32` | X1 variant trained on programs of length <= 32 | learned | global backprop |
| `private_random` | X2: each module has independent frozen random input/output codebooks | private | local MSE, single-step |
| `private_frame` | X2: each module lives in its own random orthogonal frame `R_k C` | private, structured | local MSE, single-step |
| `shared` | X3: all modules use the same frozen random codebook `C` | shared | local MSE, single-step |
| `shared_struct` | X3 variant with a smooth structured codebook (Fourier/ring embedding) | shared | local MSE, single-step |
| `adapters` | X4: private modules + linear/MLP adapters to a canonical frame | private | post-hoc, paired anchors |
| `coord` | X6: private frames with a learnable frame pulled by a few shared anchors | partially shared | local + anchor loss |

All independent modules are trained only on their own transformation; no gradient ever flows
between modules during independent training. Adapters are trained after modules are frozen.

## 4. Neural packet and runtime

The packet is a versioned dataclass: 9-byte header (version, status, repr_id, compat,
op_id, step, budget) plus a `d`-dimensional float32 payload. The header contains no state
information. The runtime is `payload <- module[op_id](payload)`; it receives only the
payload and the op id. Decoding to a symbol is a receiver operation used for scoring and
for the digital-interface ablation; decoded symbols are never fed forward.
Payload formats measured by actual serialized length: FP32, INT8 (per-packet scale),
INT4 (packed nibbles + scale), discrete codebook index (1 byte). Noise and per-hop snapping
are inference-time ablations.

## 5. Training budgets

Model: one hidden layer, width 128, GELU; `d` in {8,16,32}; Adam, lr 1e-3; batch 32 for
local training, 64 programs for joint training. `torch.set_num_threads(1)`.

| system | optimizer steps | examples / invocations |
|---|---|---|
| independent | 2000 per module (batch 32) | 64k single-step examples per module; 512k invocations for 8 modules |
| joint8 | 4000 (batch 64, length 8) | 2.05M module invocations (4x independent) |
| joint32 | 1000 (batch 64, length 32) | 2.05M module invocations (compute-matched to joint8) |
| adapters | closed-form linear / 500 MLP steps | `a` paired anchors per adapter, `a` in {1,2,4,8,12,16,24,32} |
| error sweep | 10–2000 local steps | module accuracy from ~50% to ~100% |

Joint training deliberately receives **more** invocations than independent training so that
a win for independent modules is not an artifact of a starved baseline. Both counts are
recorded. Wall time, parameter counts (trainable and total floats including frozen
codebooks), and peak process RSS are logged.

## 6. Experiments

**E1 — solver and task validation.** Two independent solvers agree on 10k random programs
per task; bijection/noncommutativity/order tests; determinism of generators. Gate: all pass.

**E2 — main composition grid.** `perm32`, `affine32` x 5 systems (`joint8`, `joint32`,
`private_random`, `private_frame`, `shared`) x 5 seeds. Evaluate lengths
1,4,8,16,32,64,128 with 256 held-out programs per length. Metrics: final accuracy, per-hop
accuracy, module accuracy, params, time, payload bytes. 50 runs.

**E3 — adapters.** `private_random` and `private_frame` on both tasks; linear and MLP
adapters; anchor counts {1,2,4,8,12,16,24,32}; 5 seeds. Metrics: end-to-end accuracy at
L in {1,8,32}, adapter mapping error on held-out states, recovered fraction, adapter params.
Prediction: `private_frame` + linear needs ~`d` anchors; `private_random` needs all 32.

**E4 — replacement.** Shared codebook, 3 independently trained versions of each op
(seeds 0,1,2). Conditions: replace 1, 4, 8 modules with same-convention versions; replace
with a private-frame module (incompatible); replace with a 24/32-coverage module; replace
with a module for a different permutation; add a 9th newly trained operation and run
programs containing it (independent vs joint retraining cost). 5 seeds.

**E5 — communication ablations.** Shared codebook, `d` in {8,16,32}, 3 seeds; FP32,
INT8, INT4, discrete index, header-only baseline; Gaussian payload noise
sigma in {0, 0.01, 0.03, 0.1, 0.3, 1.0}; per-hop snapping on/off; 25% payload dims zeroed.
Measure accuracy at L in {8,32,128} and exact serialized bytes.

**E6 — error accumulation.** `perm32`, shared codebook, 5 seeds; local budgets
{10,30,100,300,1000,2000} steps; coverage {8,16,24,32} states; label noise {0,5,10}%;
one-weak-module condition (module 3 at 30 steps, others at 2000). Fit log accuracy vs
length and compare with the product-of-per-hop-accuracy prediction. This is the primary
test of H6.

**E7 — self-organizing interface (exploratory).** Private frames with a learnable
orthogonal frame and an anchor consistency loss; anchors {0,1,2,4,8,16}; 3 seeds.
Marked unexecuted if E2–E6 exceed the compute cap.

**E8 — harder tasks (reduced).** `cond32` (d=16) and `reg64` (d=32), 3 seeds,
`shared` vs `private_random` vs `joint8`; lengths 1,4,8,16,32. Tests whether E2
conclusions survive context-dependent and multi-register structure.

## 7. Metrics

Primary: end-to-end exact-match accuracy at each length; per-hop exact-match accuracy.
Secondary: individual module accuracy (train and held-out states); error per operation
(1 - per-hop accuracy); replacement delta; alignment recovery; anchors needed for >= 95%
recovery; train/inference wall time; trainable and total parameters; adapter parameters;
serialized payload bytes; parameters retrained after replacement; failure/abstention rate
(status field). All per-seed values are retained; aggregate reports mean, sample std, and
paired per-seed deltas. Proportions use 256-program test sets (binomial s.e. <= 3.1 pp at
p=0.5); seed-to-seed std is reported separately.

## 8. Predictions and falsification

| id | prediction | falsified if |
|---|---|---|
| H1 | `shared` reaches >= 95% at L=8 and >= 90% at L=128 | < 80% at L=8 with >= 99% local accuracy |
| H2 | `private_random` and `private_frame` are near chance at L>=4 (<= 15%) | either exceeds 50% at L=4 |
| H3 | `shared` - `private` gap >= 60 pp at L=4 | gap < 20 pp |
| H4 | linear adapters on `private_frame` recover >= 95% with <= 16 anchors; `private_random` needs 32 | frame recovery fails at 32 anchors, or random recovers with <= 8 |
| H5 | same-convention replacement preserves accuracy within 2 pp; incompatible replacement collapses | replacement degrades > 10 pp |
| H6 | INT8/INT4/discrete within 2 pp of FP32 for exact modules; errors compound as ~p^L | compression costs > 10 pp at L=8, or error does not grow with L |
| H7 | independent training matches accuracy at lower invocation count and zero global retraining on replacement | joint dominates on accuracy at every budget with less total compute |

Negative results are reported as findings, not failures. If `shared` fails at L=1 we debug
capacity/optimization before scaling. If private modules compose above chance we audit for
state leakage before interpreting it.

## 9. Controls and confound accounting

Exact solver (ceiling); joint end-to-end (primary baseline); shared codebook (strong prior:
a semantic alphabet is supplied, and this is reported as extra supervision); random
codebook with the same geometry (isolates "shared" from "structured"); private codebooks
(isolates alignment); adapter parameter and anchor counts; compute-matched joint variants;
identical held-out programs across systems and seeds; payload bytes measured, not estimated;
no symbolic state between modules; module accuracy measured separately from composition.

## 10. Statistics and stopping

5 seeds for E2–E6 (exploratory). Report per-seed, mean ± sample std, and paired deltas.
Bootstrap 95% intervals over seeds for headline comparisons are reported with the caveat
that n=5 is small. No p-value-driven claims; effect sizes and intervals are primary.
Compute cap: 2 hours wall time and 2 GB RSS. If exceeded, E7/E8 are cut and marked
unexecuted. Fresh seeds and programs are reserved for a later confirmatory study.

## 11. Reproduction

```sh
py -m pytest experiments/aether-x001/tests -q
py experiments/aether-x001/src/runner.py --phase e1
py experiments/aether-x001/src/runner.py --phase e2 --seeds 0 1 2 3 4
py experiments/aether-x001/src/runner.py --phase e3 --seeds 0 1 2 3 4
py experiments/aether-x001/src/runner.py --phase e4 --seeds 0 1 2 3 4
py experiments/aether-x001/src/runner.py --phase e5 --seeds 0 1 2
py experiments/aether-x001/src/runner.py --phase e6 --seeds 0 1 2 3 4
py experiments/aether-x001/src/runner.py --phase e8 --seeds 0 1 2
py experiments/aether-x001/src/aggregate.py
```

Every run writes `results/raw/<experiment-id>.json` with config, seed, git commit, torch
version, timings, params, and metrics. Reruns are deterministic given the seed and config.

## 12. Known limitations (declared before results)

Explicit operation routing; known op decomposition; tiny finite tasks; no networking; no
learned routing; codebook is supplied supervision; adapters use paired anchors; 5 seeds;
one task instance per family; CPU-only tiny models. These bound the claims: this measures
interface mechanics, not general intelligence or internet-scale modularity.

## 13. Change log

- 2026-12-07 v1.0 frozen before E1 training. Any post-hoc change is recorded in
  `HANDOFF.md` with the reason and the affected run ids.
