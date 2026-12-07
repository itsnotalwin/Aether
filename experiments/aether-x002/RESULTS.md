# AETHER-X002 — RESULTS

Frozen gate results on branch `research/aether-x-001`. Protocol frozen before
training (`PROTOCOL.md`, `EXPERIMENT-PLAN.md`); raw evidence in `results/raw/`,
aggregates in `results/aggregated/`. Benchmark: perm32 (8 ops x 32 states),
latent dim 16, MLP(16->128->16) per operation, 4240 params/module, 3 seeds,
R0 CPU budget. All neural communication crossed a real byte boundary:
G1/G2 via encode->decode per step; G3 via a separate worker process
(`src/worker.py`) over length-prefixed pipes.

## G0 — communication integrity: PASS (23/23)

`results/protocol-tests.json`: returncode 0, 23 tests ok, 0 failures.
Covered: fp32/int8/int4/discrete round trips; empty-payload rejection;
truncation; bad magic; unsupported version; invalid status; payload-length
mismatch; CRC mismatch (corrupted payload/header); repr_id mismatch;
budget exhaustion; u32 counters beyond 255; header-only packet never
retains the sender latent (X001 regression); receiver reconstruction from
bytes in a fresh subprocess; zero/random negative controls.

## G1 — exhaustive transitions (8 ops x 32 states = 256 per seed): PASS

| condition | boundary | seed 0 | seed 1 | seed 2 |
|---|---|---|---|---|
| symbolic | n/a | 256/256 | 256/256 | 256/256 |
| neural_shared_codebook | discrete bytes | 256/256 | 256/256 | 256/256 |
| discrete | discrete index bytes | 256/256 | 256/256 | 256/256 |
| fp32 | serialized FP32 bytes | 256/256 | 256/256 | 256/256 |
| fp32_correct | FP32 + receiver snap | 256/256 | 256/256 | 256/256 |

Per-transition rows (all 256, with expected/predicted/reject) in
`results/raw/g1_seed{0,1,2}_*.json`. Zero rejects in every condition.
Cost baseline (honest): symbolic table = 256 bytes (one byte per
transition) + negligible compute; neural system = 8 x 4240 params
(33920 params, 135680 B in fp32) + 4096 B codebook (32x16 fp32).
The neural system is ~530x the symbolic storage; it buys a genuine
byte boundary and independently replaceable modules, not efficiency.

Mathematical note: when every single-step transition is exact, the
composition over any program length is exact by induction on steps,
and the driver reconstructs each state solely from received bytes.
This establishes reliable finite-state composition only — not general
intelligence, and not superiority over symbolic computation.

## G2 — independently replaceable modules: PASS

Fresh-weight modules (separate weight-init stream, identical frozen
shared codebook), swapped in with no retraining of the rest; untouched
module SHA-256 verified identical in every seed.

| condition | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| original | 256/256 | 256/256 | 256/256 |
| replace 1 (same codebook) | 256/256 | 256/256 | 256/256 |
| replace 4 (same codebook) | 256/256 | 256/256 | 256/256 |
| replace 8 (same codebook) | 256/256 | 256/256 | 256/256 |
| different codebook, no adapter | 256/256 rejects | 256/256 rejects | 256/256 rejects |
| different codebook + adapter | 0.875 | 0.8125 | 0.8125 |
| wrong operation (genuinely different) | 15/256 | 15/256 | 15/256 |

- Incompatible-codebook: every packet rejected `repr_id_mismatch`
  (abstain, never guessed). The receiver's declared codebook was never
  silently swapped.
- Adapter: receiver-side affine map (17x16 = 272 params, 1088 B fp32,
  costed in the G2 raw summary). Accuracy 0.833 mean is in-sample
  (fitted on the same 32 paired codewords it is evaluated on) — see
  LIMITATIONS.md. It demonstrates the declared-adapter path exists
  and is costed; it is not held-out evidence of adapter quality.
- Wrong-operation control: independently trained on disjoint wrong ops
  (per-op state differences 27–32 of 32, `tasks2.make_wrong_ops`);
  accuracy collapses to 15/256 (0.059) as required. This control is
  valid where X001's was not (X001 regenerated the correct ops).

## G3 — long chains through the separate-process worker: PASS

Paired programs (10 per length, identical across conditions), executed
against a fresh `worker.py` subprocess per condition; only v2 packets
cross the pipe. Lengths 8/32/128/256/512/1024, 3 seeds.

Every condition scored final accuracy 1.000 and per-hop accuracy
1.0000 at every length and seed, with zero abstentions/rejects.
First-error position equals length (no error) throughout.

Actual transmitted bytes per hop (payload + 28 B packet overhead):
fp32 92 B/hop (94208 B at L1024), fp32_correct 92, int8 48
(49152), int4 40 (40960), discrete 29 (29696). Representation storage
overhead included: shared codebook 4096 B fp32 (32x16) held by both
sides; neural params 33920 (135680 B fp32) vs symbolic table 256 B.

L1024 latency (mean of 10 programs): totals 240–400 ms per program
across conditions/seeds; serialization fp32 ~9 ms, int8 ~28 ms,
int4 ~35 ms, discrete ~13 ms; deserialization fp32 ~15 ms,
fp32_correct ~31 ms (snap), int8 ~25 ms, int4 ~43 ms,
discrete ~15 ms. Full per-length breakdown in
`results/aggregated/g3-summary.json`; per-program rows in
`results/raw/g3_seed*_*.json`.

## Frozen success criteria — verdicts

1. G0 all pass, no hidden payload/bypass: MET (23/23; byte-only
   boundary audited in-process for G1/G2 and cross-process for G3).
2. All 256 transitions correct, clean discrete: MET (all seeds).
3. >=99% clean L1024 accuracy (discrete): MET (1.000, all seeds).
4. Same-codebook replacements preserve performance: MET (1/4/8).
5. Incompatible abstains; adapter only declared+costed; wrong-op
   fails as expected: MET (adapter accuracy in-sample, disclosed).
6. Byte counts verified from actual wire bytes: MET.

## What this does and does not establish

Established: independently trained neural modules can interoperate
reliably over a genuine serialized boundary on this finite-state
benchmark, with replaceable modules and explicit abstention.
Not established: any superiority over symbolic computation (the 256 B
table is exact, cheaper, and faster), generalization beyond
memorized finite-state transitions, or suitability for open-ended
tasks. Stage D PRRT remains deprioritized; Stage E was not executed.
