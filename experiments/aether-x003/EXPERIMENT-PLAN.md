# AETHER-X003 — EXPERIMENT-PLAN (FROZEN before substantive training)

Frozen: 2026-12-08. Resource class: **R0** (strict). CPU-only, single thread,
3 fresh exploratory seeds (0, 1, 2) unless a gate stops earlier. No merging,
no PRRT resumption, no Stage E. Deliverable directory:
`experiments/aether-x003/`. X002 source and results are preserved unchanged;
all corrections live in X003.

Baseline: X002 at `1d73c2b54237efac38efa5a3b01bd7646b6544f3` on
`research/aether-x-001`.

## Research question

Can AETHER's independently trained neural components learn transferable
computational capabilities, rather than memorize every possible transition?

X002 demonstrated reliable finite-state interoperability over exhaustive
training (all 256 transitions seen). X003 asks whether the mechanism
generalizes to **state combinations never encountered during training**,
and whether continuous (non-snapping) communication survives long chains.

## Phase A — protocol defects (close before training)

Items A1–A10 from the X003 brief, implemented in copied-forward X003 modules
(`src/packet3.py`, `src/worker3.py`, `src/chains3.py`):

- A1 `loop_step` undefined in the X002 worker rejection handler → fixed by
  carrying the parsed/attempted step explicitly through the handler.
- A2 `REASONS` defined after `main()` in X002 `chains.py` → module-top
  definition in a shared `src/reasons.py` used by worker and drivers.
- A3/A4 Malformed packets are tested **through the actual worker process**
  (subprocess pipe), asserting a well-formed FAIL reply and continued worker
  availability for a subsequent valid request.
- A5/A6 Byte accounting counts request bytes, reply bytes, and **both**
  4-byte framing prefixes; one-way packet sizes are reported separately from
  complete round-trip costs.
- A7 Adapter/codebook storage accounting uses actual tensor dtype and
  `nbytes` (no assumed fp32 size).
- A8 Documented: CRC-32 detects accidental corruption; it is **not**
  authentication.
- A9 Frame-size limits (`MAX_FRAME_BYTES`), counter validation (u32 ranges
  and `step <= budget` enforced at both encode and worker receive), and
  bounded worker timeouts in the client.
- A10 Every written result/checkpoint file is verified on disk and present
  in the pushed remote commit (`scripts/verify_files.py` compares the local
  manifest against `git ls-tree` of the remote head).

## Phase B — genuine continuous communication

Using the **existing X002 checkpoints** (`seed0/1/2`, `results/checkpoints/
perm32_seed*.npz` — no retraining), evaluate 7 conditions over paired
programs at lengths 8/32/128/1024:

| condition | encoding | next-hop input |
|---|---|---|
| fp32_free | fp32 | actual decoded output vector |
| fp32_snap | fp32 | decoded vector snapped to nearest codeword |
| int8_free | int8 | actual decoded output vector |
| int8_snap | int8 | snapped |
| int4_free | int4 | actual decoded output vector |
| int4_snap | int4 | snapped |
| discrete | discrete index | codeword of decoded index |

Free-running conditions feed the decoded vector **directly** into the next
operation. They never convert to a state index and reconstruct a canonical
codeword. The symbolic solver runs isolated (scoring only) and never touches
runtime state. Metrics per length: final accuracy, per-hop accuracy,
first-error position, mean/max drift (`||y||`, distance to nearest codeword,
cosine to expected codeword), complete-program success, actual bidirectional
bytes (request + reply + both framing prefixes), rejection rate, latency.

## Phase C — generalization benchmark (frozen task definition)

State: two independent registers `a, b ∈ {0..31}`; 1,024 combinations.
Notation: state index `s = 32*a + b`; `a = s // 32`, `b = s % 32`.

Eight operations (exact frozen task definitions; seven are bijections and
COND_INC is intentionally many-to-one at the b=15/16 boundary; see
`src/regops.py`):

| op | name | `(a,b) ->` |
|---|---|---|
| 0 | INC_A | `((a+1)%32, b)` |
| 1 | DEC_A | `((a-1)%32, b)` |
| 2 | INC_B | `(a, (b+1)%32)` |
| 3 | DEC_B | `(a, (b-1)%32)` |
| 4 | SWAP | `(b, a)` |
| 5 | ADD_B_TO_A | `((a+b)%32, b)` |
| 6 | ADD_A_TO_B | `(a, (a+b)%32)` |
| 7 | COND_INC | `((a+1)%32, b)` if `b >= 16` else `(a, (b+1)%32)` |

Seven are bijections on the 1,024-state space; COND_INC is many-to-one at
the b=15/16 boundary ((a,15) and (a−1,16) both map to (a,16)).
Noncommutativity witness (frozen): op5 then op6 ≠ op6 then op5.

Reference solver: `src/regops.py` implements the formulas directly;
`src/regops_alt.py` is an **independently implemented** solver using a
different decomposition (bit-level / rotate-based arithmetic) written to
cross-check, never to compute runtime answers. Exhaustive agreement over
all 8×1,024 transitions is a required test. The solver is used only to
generate training targets and final scoring.

### Held-out split (frozen, `SPLIT_SEED = 20261208`)

All 1,024 combinations are partitioned by a seeded shuffle (algorithm and
seed frozen in `src/splits3.py`; manifest written to `results/splits.json`):

- **train**: 640 combinations (62.5%)
- **validation**: 192 combinations (18.75%)
- **test**: 192 combinations (18.75%)

Guarantees (asserted in tests, recorded in the manifest): disjoint
partitions; every register value 0..31 appears in train for **both**
registers; ≥25% of combinations withheld (37.5% here); validation ∩ test = ∅.
Target-state overlap (fraction of train targets/op that fall in each split)
is computed and documented per split. No lookup table of withheld
transitions exists anywhere in model/runtime code; withheld targets are
generated only by the reference solver at scoring time.

Two distinct generalization questions are kept separate throughout:
(a) unseen **values** (not tested here — every value is trained), and
(b) unseen **combinations of known values** (the X003 question).

## Phase D — representation architectures (controlled candidates)

All D1–D4 use the same per-operation module shape where applicable
(MLP 2·d → 128 → 2·d, GELU) and the same training budget; parameter counts
are recorded per architecture. D5 is exact-by-construction and cost-counted.

- **D1 full-state codebook**: one independent vector per combination
  (1,024 × d). Memorization-oriented comparison.
- **D2 factored representation**: shared per-register codebooks
  (32 × d each, one shared table for both registers); a state packet is the
  concatenation `[code(a); code(b)]`. The codec performs **no**
  transformation — composition is concatenation only.
- **D3 learned compositional representation**: trainable per-register
  embeddings (32 × d, learned jointly with a **single** module in a
  three-party protocol) under a locality constraint: each register embedding
  is trained only through examples where that register varies with the other
  fixed to a small anchor set, then frozen before per-op modules train.
  D3 is explicitly a **jointly optimized** representation (not independently
  learned per module); this distinction is stated in every D3 result row.
- **D4 conventional neural baseline**: one monolithic network receiving the
  same information (concatenated register codewords from the D2 factored
  codebook plus a one-hot op_id) and predicting the output codeword pair.
  Parameter-near-matched to one D2 module + conditioning.
- **D5 symbolic baseline**: exact formulas from `regops.py` (NOT an
  exhaustive table). Storage = a few dozen bytes of constants; communication
  = the same factored packet it chooses to emit (costed identically);
  runtime measured.

## Phase E — single-step generalization gate (frozen thresholds)

Train independent per-op modules on **train combinations only** (inputs and
targets restricted to the train partition; targets generated by the solver).
Evaluate exact-match accuracy: per-register accuracy and complete-state
accuracy, on seen (train), unseen validation, and — only after
configurations are frozen — held-out test.

3 fresh exploratory seeds. Budget per module (frozen): full-batch Adam,
lr 1e-3, **3,000 steps**, CPU 1 thread. (X002 used 2,000 steps on 32
examples; 640 examples/op here justify the modest increase; this is fixed
before training and will not be escalated after seeing results.)

**Frozen continuation thresholds** (evaluated on the validation partition;
test is reported but never used for selection):

- seen-state accuracy ≥ 95% (train partition, complete-state), and
- held-out combination accuracy ≥ 90% (validation partition, complete-state),

for an architecture to pass the gate **for all 3 seeds** (mean is reported
but the gate is per-seed-minimum — stricter, and frozen as such).

If no architecture passes: stop substantive training, investigate
representation/task difficulty in the write-up, and do **not** escalate
budgets or grids. Phases F/G are skipped and reported as not-run-by-gate.

## Phase F — generalized computation chains (only if E passes)

Programs of lengths 8/32/128/1024 over the 8 ops, through the genuine
bytes-only worker boundary, starting from train-, validation-, and
test-partition states. Record final-state accuracy, per-hop accuracy,
first-error position, errors on previously unseen combinations,
complete-program success, transmitted bytes (bidirectional),
representation storage, model storage, end-to-end latency, rejection and
failure rates. Programs remaining within train combinations are reported
separately from programs traversing unseen combinations (classified by the
symbolic trajectory, scoring-side only).

## Phase G — generalized module replacement (only if F passes)

Replacement modules trained independently (fresh weight stream, same
representation convention, same budget) on train combinations only.
Replace-one and replace-all; untouched weights verified bit-identical by
SHA-256. Evaluate on validation/test combinations and long programs.
Controls: a genuinely incompatible representation (different codebook →
must abstain) and an incorrect-operation control (modules trained on a
permuted op assignment → must fail).

## Scientific controls and reporting rules

- Equal supervision: every neural architecture sees exactly the same
  train-partition transitions per op.
- Parameter counts and analytical FLOPs recorded per architecture.
- Representation structure is separated from learned transformation ability
  (D2's factorization is externally supplied structure; no claim of emergent
  semantics from it).
- No deterministic symbolic operation inside any codec: codecs in D1–D3
  only encode/decode; all transformation is the learned module's.
- Success on unseen combinations is reported as exactly that — not as
  unrestricted reasoning.
- Negative results are preserved and reported with the same prominence.

## Deliverables

`EXPERIMENT-PLAN.md` (this file), `CONTEXT.md`, `PROTOCOL3.md` (X003 deltas),
protocol regression tests (in-process + through-worker), continuous-drift
evaluation + results, benchmark + reference solvers, split manifests,
architecture implementations, raw + aggregated results, resource
comparisons, `RESULTS.md`, `LIMITATIONS.md`, `HANDOFF.md`. Commit and push
to `research/aether-x-001`; update PR #2; verify the exact remote commit
contains every manifest file. **Do not merge.**
