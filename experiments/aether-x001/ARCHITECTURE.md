# AETHER-X001 — architecture

## 1. State, modules, codecs

State space `S = {0..N-1}`, `N in {32,64}`. A module `k` implements a bijection
`P_k : S -> S`. It is an MLP `f_k : R^d -> R^d` with one hidden layer (width 128, GELU)
and a linear readout. The module is trained only on its own single-step mapping.

A **codec** maps states to payloads: `C : S -> R^d`, unit-norm rows. Three codec regimes:

- **shared**: one frozen `C` used by every module for both input and output. Modules learn
  `C[s] -> C[P_k(s)]`. This is X3.
- **private_random**: module `k` has frozen independent `C_in^k` and `C_out^k`; it learns
  `C_in^k[s] -> C_out^k[P_k(s)]`. Composition A->B feeds `C_out^A` into `C_in^B`, which is
  out of distribution. This is X2.
- **private_frame**: module `k` has one random orthogonal frame `R_k` and uses
  `R_k C` for both input and output; the true map between modules is `R_B R_A^T`, i.e. an
  unknown rotation. This models independently trained representations that are equal up to
  a rotation, and is the structured private case.

The structured shared codec `shared_struct` uses a smooth ring/Fourier embedding
`[cos(2 pi s/N), sin(2 pi s/N), cos(4 pi s/N), ...]` truncated/padded to `d`, so that
nearby states have nearby codes. This tests whether geometry, not just sharing, matters.

## 2. Independent training

For each module and each state `s` in its training subset:
input `x = C_in[s]`, target `y = C_out[P_k(s)]`, loss `||f_k(x) - y||^2` (optionally cosine).
Adam, lr 1e-3, batch 32, 2000 steps by default. No other module is in the graph; no
end-to-end gradient; no shared optimizer state. Module accuracy is measured by nearest-code
decoding of `f_k(C_in[s])` against `C_out`.

## 3. Joint baseline (X1)

A learned codebook `C_theta in R^{N x d}` (rows unit-normalised) plus the same per-op MLP
cores. Forward: `x_0 = C_theta[s_0]`; for each op, `x_{t+1} = f_{op_t}(x_t)`; logits
`x_L @ C_theta^T`; cross-entropy against the final state. Trained end-to-end on programs of
length <= 8 or <= 32. This is the conventional baseline. It receives 4x the module
invocations of the independent systems in the main grid.

## 4. Adapters (X4)

The protocol defines a canonical frame (the shared codebook `C`). For each private module
we fit two maps on a set `A` of paired anchors:

- `out_k : R^d -> R^d` such that `out_k(C_out^k[s]) ~= C[s]` for `s in A`;
- `in_k : R^d -> R^d` such that `in_k(C[s]) ~= C_in^k[s]` for `s in A`.

A chain applies `in_A` to the canonical start code, then alternates
`f_k -> out_k -> in_next`, and decodes the final canonical payload. Linear adapters are
closed-form ridge least squares (deterministic, no epochs). MLP adapters are one hidden
layer of width 64 trained for 500 Adam steps on the anchors. Adapter parameter counts are
reported. Anchors are random state subsets; evaluation includes states outside `A`.

## 5. Replaceable modules (X5)

Modules are interchangeable if they share the codec convention. Replacing module `k` with
another independently trained version requires no change to the other modules and no global
gradient step. Incompatible modules (private frame, wrong permutation, partial coverage)
are expected to break the chain; adapters may restore them. A new operation is added by
training one new module; the joint baseline must be retrained end-to-end.

## 6. Runtime and leakage boundary

```
payload = C[start]                      # receiver-side encode, allowed
for op in program:
    payload = module[op](payload)       # module sees only payload
    # optional: payload = quantize(payload) / snap(payload)
final = nearest_code(payload)           # receiver-side decode, scoring only
```

The runtime signature is `run(program, start_code, modules) -> payload`; it never receives
`s_t` for `t > 0`. The exact solver computes the true trajectory in a separate function
used only for labels and scoring. A leakage test replaces the payload at step 1 with a
constant and asserts accuracy collapses; a code-inspection test asserts the runtime does not
call the solver.

## 7. Packet protocol

See `PROTOCOL.md`. Header: 9 bytes (version, status, repr_id, compat, op_id, step, budget).
Payload: `d` float32 = `4d` bytes; INT8 = `d+4`; INT4 = `ceil(d/2)+4`; discrete index = 1
byte. Actual serialized lengths are measured, not estimated.

## 8. Parameter accounting

Trainable: module MLPs, learned joint codebook, learned frames/adapters. Frozen: random
codebooks, frames (except X6), quantizer scales. Total floats include frozen codebooks so
that a shared codebook is not hidden from the parameter budget. Shared codebook supervision
is reported as an extra prior, not as free parameters.
