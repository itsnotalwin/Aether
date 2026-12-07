# AETHER-X002 EXPERIMENT PLAN (frozen)

Frozen 2026-12-07 before any X002 training or experiment execution. Any change after this
freeze must be recorded as a dated amendment with rationale; frozen criteria are evaluated
as written.

## Research question

Can independently trained neural modules perform reliable **long-chain** computation when
they communicate **only through genuinely serialized packets** — no shared live tensors,
no global retraining, receivers reconstructing inputs exclusively from received bytes?

## Background forcing this design

- Stage D (PRRT routing, commit `13603cf0060ddbddb2d2aea25d509b3d68ab71ea`) failed its
  frozen continuation criteria. PRRT is deprioritized; Stage E is **not** executed.
- X001 audit (`../aether-x001/AUDIT.md`): the v1 "packet" never crossed any boundary —
  `fp32`/header-only paths returned the live tensor, no deserialization existed, counters
  wrapped at 255, `repr_id` was 16-bit. X001 results are historical evidence only and are
  **not** assumed to demonstrate interoperability. X001 stays unchanged.

## Frozen setup (R0, CPU only, one thread)

- Benchmark: `perm32` — 8 permutations of 32 states, seed 20261207 (X001 construction).
- Latent dim 16; module = MLP(16 to 128 to 16) GELU, 4,240 params (X001 architecture).
- Representation streams separated from weight streams (`src/codebook.py`, `src/models2.py`).
  Shared codebook seed `1000+s`; incompatible codebook seed `555000+s`; seed `s in {0,1,2}`.
- Per-module local training only: Adam lr 1e-3, full-batch MSE to next-state codeword,
  2000 steps, `torch.manual_seed(weight_seed)`. No joint/global fine-tuning anywhere.
- Protocol: packet v2 (`PROTOCOL.md`), frozen before training. Byte counts, latencies,
  codebook storage, and parameter counts are measured and reported for every condition.

## Gates (run in order; a failed gate stops the pipeline)

### G0 — communication integrity (before any training claims)

`py -3 -m unittest discover -s tests -v` (23 tests): round trips (fp32/int8/int4/discrete),
empty/truncated/corrupt/malformed rejection, `repr_id` and version checks, payload-length
mismatch, u32 counters beyond 255, header-only regression (must never retain the latent),
receiver reconstruction from bytes in a fresh subprocess, zero/random negative controls.
**Pass:** all tests pass. Recorded in `results/protocol-tests.json`.

### G1 — exhaustive transitions (primary endpoint)

All 8 ops x 32 states = 256 transitions, per seed. Conditions:

| condition | boundary | note |
|---|---|---|
| `symbolic` | n/a | exact lookup table; 256 B table + op table cost reported |
| `neural_shared_codebook` | discrete bytes | independently trained modules, frozen shared codebook |
| `fp32` | serialized FP32 bytes | continuous latent over the wire |
| `fp32_correct` | serialized FP32 + receiver snap | explicit correction, reported separately |
| `discrete` | discrete index bytes | same as neural_shared_codebook, named for the wire format |

Per-transition errors recorded (not just accuracy). **Pass:** all 256 correct for the clean
discrete condition; if so, arbitrary-length deterministic composition follows mathematically
(induction over exact single steps) — stated as such, **not** as general-intelligence evidence.

### G2 — independently replaceable modules

Fresh-weight modules trained identically over the **same frozen codebook**, swapped in
without retraining the rest; untouched-module SHA-256 verified identical.
Conditions: original; replace 1 / replace 4 / replace all 8 (same codebook); different
codebook (must abstain via `repr_id_mismatch`); different codebook + alignment adapter
(receiver-side, cost counted); genuinely wrong operation (at least 24/32 states differ per
op, `tasks2.make_wrong_ops` seed 777001 — X001's control regenerated the correct ops and is
superseded). Receiver's declared codebook is **never** silently swapped.

### G3 — long chains (only if G1 and G2 pass)

Lengths L in {8, 32, 128, 256, 512, 1024}, paired programs (same programs across conditions),
executed through the separate-process worker (`src/worker.py`) so only bytes cross.
Conditions: symbolic; fp32; fp32+correction; int8; int4; discrete. Recorded: final accuracy,
per-hop accuracy, first-error position, actual transmitted bytes, codebook storage overhead,
serialization/deserialization latency, total latency, failure/abstention rates.

## Frozen success criteria

1. All G0 tests pass; no hidden payload or shared-object bypass (byte-only boundary audited).
2. All 256 transitions correct in the clean discrete condition.
3. At least 99% clean long-chain accuracy at L1024 (discrete condition).
4. Same-codebook independently trained replacements preserve performance (1/4/8 swapped).
5. Incompatible-codebook replacement abstains; adapter replacement works only with the
   declared, cost-counted adapter; wrong-operation replacement fails as expected.
6. Byte counts and communication overhead verified from actual wire bytes.

Meeting these establishes only reliable **finite-state** neural interoperability over a
genuine byte boundary. It establishes no superiority over symbolic computation and no
general intelligence. If a gate fails, the failure mechanism is identified before any
further training; budgets are not escalated to chase a pass.

## Budgets and stop rules

Strict R0: CPU only, single thread, no downloads, no paid resources, three seeds only.
Stop immediately if G0 fails (fix protocol, re-freeze, rerun). No distributed training,
internet deployment, language modelling, or larger state spaces in X002.
