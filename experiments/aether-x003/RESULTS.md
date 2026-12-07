# AETHER-X003 — RESULTS

Date: 2026-12-08. Branch `research/aether-x-001`. Baseline preserved:
X002 at `1d73c2b54237efac38efa5a3b01bd7646b6544f3`. All X003 corrections were
applied in `experiments/aether-x003/`; X002 source/results were not changed.
PR #2 was not merged; PRRT was not resumed; Stage E was not launched.

## Bottom line

**The frozen Phase E generalization gate failed for every architecture.**
Factored representations generalize substantially better than a full-state
codebook (validation complete-state mean ≈0.737 for D2 and ≈0.752 for the
jointly optimized D3 vs ≈0.0005 for D1), but none reached the frozen
per-seed-minimum thresholds (seen ≥0.95 and held-out validation ≥0.90).
The failure is concentrated in the two cross-register addition operations:
D2/D3 validation complete-state accuracy is ≈0.024–0.026 for ADD_B_TO_A and
ADD_A_TO_B, while the five single-register/swap operations are 1.000.
COND_INC is intermediate (D2 ≈0.846; D3 ≈0.969). Consequently Phases F and G
were correctly **not run**.

Separately, Phase B shows that X002's long-chain reliability depended on
per-hop re-snapping to a canonical codeword. When the actual decoded vector
is fed forward without snapping, every free-running FP32/INT8/INT4 condition
collapses by length 128 (and INT4/INT8 much earlier).

## Phase A — protocol defects closed

Fixed in X003 copies, with regression tests through the real worker process:

1. `loop_step` undefined-variable defect in the X002 rejection handler:
   fixed by explicitly carrying parsed/attempted step and budget into the
   handler in `src/worker3.py`.
2. `REASONS` defined after `main()` execution in X002 `chains.py`: fixed by a
   module-top shared table in `src/reasons.py`.
3. Malformed packets are now exercised through the actual `worker3.py`
   subprocess, not only `decode_packet`: bad CRC, bad magic, representation
   mismatch, invalid op, and truncated packet each produce a well-formed FAIL
   reply, after which the same worker serves a valid request.
4. Controlled rejection and continued availability are asserted by those
   worker-process tests.
5. Request bytes, reply bytes, and both 4-byte framing prefixes are counted;
   Phase B reports request/reply/round-trip separately.
6. One-way packet size is distinguished from complete round-trip cost. At
   dim 16, one packet is 28 overhead bytes + payload; each framed direction
   adds 4 bytes. FP32/INT8/INT4/discrete packet payloads are 64/20/12/1 B.
7. Storage accounting uses actual dtype/`nbytes` (e.g. preserved X002
   codebooks are float64: 4,096 B, not an assumed float32 size).
8. CRC-32 is documented as accidental-corruption detection only, **not**
   authentication (`PROTOCOL3.md`).
9. Frame-size limit is `MAX_FRAME_BYTES = 1,048,576`; counters are validated
   (`u32` ranges and `step <= budget`); the client has a bounded 30 s worker
   timeout.
10. Deliverable existence is checked locally and against the pushed commit by
    `scripts/verify_files.py` (see `HANDOFF.md` for the remote verification
    result).

Regression suite: **24 tests pass** (`tests/test_protocol3.py`, 14 tests;
`tests/test_benchmark3.py`, 10 tests; `python -m unittest discover`).

## Phase B — genuine continuous communication

Method: preserved X002 perm32 checkpoints (seeds 0–2), no retraining.
Seven conditions × lengths 8/32/128/1024 × 10 programs/seed, through the
bytes-only worker boundary. Free conditions feed the actual decoded output
vector into the next operation; they do **not** decode to a state index and
reconstruct the canonical vector. Snapping conditions explicitly snap.
The symbolic trajectory is scoring-only. Raw files:
`results/raw/b_seed{0,1,2}_*.json`; aggregate:
`results/aggregated/phaseB-summary.json`.

Mean final-state accuracy across seeds (per-hop accuracy in parentheses):

| condition | L8 | L32 | L128 | L1024 | mean first error @1024 | reject programs @1024 |
|---|---:|---:|---:|---:|---:|---:|
| fp32_free | 1.000 (1.000) | 1.000 (1.000) | 0.000 (0.410) | 0.000 (0.076) | 47.2 | 0/30 |
| fp32_snap | 1.000 | 1.000 | 1.000 | 1.000 | — | 0/30 |
| int8_free | 1.000 (1.000) | 0.000 (0.629) | 0.067 (0.172) | 0.000 (0.026) | 18.7 | 30/30 |
| int8_snap | 1.000 | 1.000 | 1.000 | 1.000 | — | 0/30 |
| int4_free | 0.667 (0.913) | 0.000 (0.270) | 0.033 (0.090) | 0.000 (0.016) | 7.8 | 30/30 |
| int4_snap | 1.000 | 1.000 | 1.000 | 1.000 | — | 0/30 |
| discrete | 1.000 | 1.000 | 1.000 | 1.000 | — | 0/30 |

Interpretation:

- Every non-snapping condition diverges. FP32 free-running survives to
  length 32, then mean drift becomes enormous by 128 and NaN-contaminated by
  1024 in the aggregate metrics. INT8 free-running fails by length 32
  semantically; at 1024 all 30 programs also hit rejection (non-finite /
  out-of-range decoded payloads terminate the program). INT4 free-running is
  already imperfect at length 8 (0.667 final) and collapses immediately.
- Every snapping condition and discrete transmission remains perfect,
  including at length 1024. This isolates the mechanism: X002's
  length-1024 success was produced by canonicalization at every hop. That
  is a legitimate discrete-state protocol, but it is not evidence for
  robust continuous latent communication.
- Complete round-trip bytes at L1024 (when uninterrupted): FP32 196,608 B;
  INT8 snap 106,496 B; INT4 snap 90,112 B; discrete 67,584 B. Free-running
  INT8/INT4 L1024 round-trip means are lower only because programs terminate
  early after rejection; they are not successful cheaper completions.

## Phase C — frozen benchmark and split

State space: registers `a,b ∈ 0..31` (1,024 combinations). Eight frozen ops:
INC_A, DEC_A, INC_B, DEC_B, SWAP, ADD_B_TO_A, ADD_A_TO_B, COND_INC.
Seven are bijections; COND_INC is intentionally many-to-one at b=15/16.
Ops 5/6 provide the frozen noncommutative pair (5-then-6 ≠ 6-then-5).

Verification: primary solver `src/regops.py` and independent solver
`src/regops_alt.py` (bitwise ripple-carry arithmetic, branchless conditional)
agree on all 8×1,024 = 8,192 transitions; 0 mismatches. The independent
solver is test/scoring-side only.

Split (`SPLIT_SEED=20261208`, manifest `results/splits.json`):
train 640, validation 192, test 192. Partitions are disjoint and cover all
1,024 states; every value 0..31 appears in train for both registers; withheld
fraction is 37.5%. Validation/test are disjoint. Train targets overlap all
partitions as a property of the state space and are documented per-op in the
manifest (e.g. op0 train-input targets: 61.41% train / 18.91% validation /
19.69% test). This is input-combination generalization with all individual
values seen; it is not unseen-value generalization.

Important correction preserved in the record: an early rotate-based draft of
the cross-check solver was wrong (a 5-bit rotate is not an increment) and was
replaced before any training; the shipped `regops_alt.py` has zero mismatches.

## Phase D — architectures and resource use

- **D1 full-state codebook:** 1,024 independent vectors (float64 table =
  262,144 B) + eight modules (66,816 params; 267,264 B fp32). Memorization
  control.
- **D2 factored:** shared 32×16 component codebook (float64 = 4,096 B);
  packet = concatenation `[code(a); code(b)]`; codec performs no transform.
  Eight modules = 66,816 params / 267,264 B fp32; 16,384 FLOPs/op.
- **D3 learned factored, jointly optimized:** trainable shared embeddings
  localized by anchor contexts ({0,7}) during joint probe training (1,500
  steps), then frozen; per-op modules then train. This is **jointly
  optimized**, not independently learned per module. Same deployed storage
  as D2; the discarded probe adds 8,352 training-only params.
- **D4 conventional joint baseline:** same D2 input information + one-hot op;
  one monolithic network (9,376 params; 37,504 B fp32; 18,432 FLOPs/use).
  It is much smaller in total storage than eight separate modules because it
  shares one network across ops; total FLOPs/use are comparable.
- **D5 symbolic baseline:** exact formulas, no table; counted as 32 B of
  constants and 0 learned params. It is exact by construction and is not a
  neural result. Its advantage is precisely that the task formulas are known
  exactly; no artificial inefficiency was added.

See `results/aggregated/resources.json` for the machine-readable comparison.

## Phase E — single-step generalization gate: FAILED for all architectures

Frozen protocol: train on train-partition inputs only; 3,000 full-batch Adam
steps/module (lr 1e-3), CPU/1 thread; gate = per-seed minimum over seeds 0,1,2
of seen (train complete-state) ≥0.95 **and** held-out (validation
complete-state) ≥0.90. Test was evaluated for reporting after the frozen
configuration; it was not used for selection.

Gate outcome:

| architecture | seen min | seen mean | held-out val min | held-out val mean | gate |
|---|---:|---:|---:|---:|---|
| D1 full-state | 0.9936 | 0.9944 | 0.0000 | 0.0005 | FAIL |
| D2 factored | 0.9955 | 0.9971 | 0.7305 | 0.7368 | FAIL |
| D3 learned factored (joint) | 0.9979 | 0.9984 | 0.7493 | 0.7524 | FAIL |
| D4 joint baseline | 0.7145 | 0.7221 | 0.6790 | 0.6884 | FAIL |
| D5 symbolic | 1.0000 | 1.0000 | 1.0000 | 1.0000 | n/a (exact formulas) |

Mean complete-state accuracy by partition:

| architecture | train | validation | test |
|---|---:|---:|---:|
| D1 | 0.9944 | 0.0005 | 0.0002 |
| D2 | 0.9971 | 0.7368 | 0.7424 |
| D3 (joint repr.) | 0.9984 | 0.7524 | 0.7511 |
| D4 | 0.7221 | 0.6884 | 0.6884 |
| D5 | 1.0000 | 1.0000 | 1.0000 |

Where the neural failure occurs (validation means, D2/D3):

- INC_A, DEC_A, INC_B, DEC_B, SWAP: **1.000** for D2 and D3. Single-register
  transformations and swap transfer perfectly to unseen combinations when
  the representation is factored.
- ADD_B_TO_A / ADD_A_TO_B: **≈0.024–0.026** complete-state for D2/D3.
  The untouched register is perfect (1.000); the register that must equal
  `(a+b) mod 32` is almost always wrong. D4 shows the same pattern
  (≈0.026–0.031 validation) despite much poorer seen fitting, so this is not
  a D2-specific optimization accident.
- COND_INC: D2 ≈0.846 (error confined to A), D3 ≈0.969 (error confined to A);
  the conditional branch choice itself is largely learned under D3 but not
  perfectly transferred under D2.
- D1: seen ≈0.994 but validation/test ≈0 for every op and ≈0.031 per-register
  (chance for a 32-way register choice is 0.03125). Independent full-state
  vectors provide no compositional path to unseen combinations.

Scientific interpretation (bounded):

1. Factorization is doing real work: it converts an unseen combination into
   two seen components, and that suffices for ops whose output components are
   copies/permutations of input components (inc/dec/swap).
2. Factorization alone does not supply the missing computation: modular
   addition of two register values is a genuinely joint function of the
   pair. Under MSE on codewords with a frozen arbitrary (non-arithmetic)
   geometry, the modules fit seen pairs but do not extrapolate the addition
   table to unseen pairs. D3's locally learned geometry helps COND_INC
   somewhat but barely helps addition.
3. D-nowhere near the 0.90 gate: even the best neural architecture's mean
   held-out accuracy (0.7524) is ~15 points short, and its worst op is at
   chance-like complete-state accuracy. Raising the training budget is
   explicitly prohibited by the frozen plan after a gate failure and, more
   importantly, D2/D3 already fit seen data at ≈0.997–0.998; the bottleneck
   is the inductive bias/geometry for cross-register arithmetic, not seen-set
   optimization (for D1–D3).

This is a rigorous negative result for the frozen budget/architecture family,
not a proof that no neural interface can compositionally generalize.

## Phases F and G — not run (gate)

Because no architecture passed Phase E, generalized long-chain evaluation
(Phase F) and generalized module replacement (Phase G) were **not executed**,
per the frozen stop rule. No `chains_f.py`/`replace_g.py` results are claimed.
The only long-chain evidence in X003 is Phase B on preserved X002 checkpoints.

## Gate summary

| phase | outcome |
|---|---|
| A protocol defects | PASS (fixes + through-worker regressions) |
| B continuous communication | NEGATIVE for free-running vectors; snapping/discrete perfect |
| C benchmark/split | PASS (independent solvers agree; split guarantees hold) |
| D architectures | implemented and cost-counted |
| E single-step generalization gate | **FAIL for D1–D4** |
| F generalized chains | NOT RUN (Phase E gate) |
| G generalized replacement | NOT RUN (Phase E gate) |

## Answer to the final research question

Can AETHER's independently trained neural components learn transferable
computational capabilities rather than memorize every transition? **Within
this frozen X003 test: only partially, and not sufficiently.** Factored
components transfer perfectly for copy-like/permutation operations on unseen
combinations, but independently trained modules did not learn transferable
cross-register modular addition under the frozen protocol. The full-state
codebook does not transfer at all. A rigorous negative result is therefore
the X003 finding for the addition-dependent part of the capability.
