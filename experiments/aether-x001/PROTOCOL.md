# AETHER-X001 — neural packet protocol v1 (in-process)

## 1. Purpose

Define a minimal, versioned latent message so that independently trained modules can be
composed and later distributed. The protocol separates the **neural payload** (the only
thing that influences computation) from **transport metadata** (routing, compatibility,
budget, status). Metadata must never encode the correct task answer.

## 2. Logical packet

| field | type | bytes | meaning |
|---|---|---|---|
| version | u8 | 1 | protocol version, currently 1 |
| status | u8 | 1 | 0 ok, 1 degraded, 2 failure/abstain |
| repr_id | u16 | 2 | 16-bit hash of the emitting codec identity |
| compat | u16 | 2 | 16-bit hash of the module compatibility set |
| op_id | u8 | 1 | operation identifier (already known from the program) |
| step | u8 | 1 | invocation index, 0-based |
| budget | u8 | 1 | maximum steps allowed for this program |
| payload | f32[d] / i8[d] / i4[d] / u8 | 4d / d / ceil(d/2) / 1 | latent payload |

Header = 9 bytes. Serialization is little-endian; INT4 packs two signed nibbles per byte.
INT8 and INT4 carry a 4-byte per-packet symmetric scale. The discrete format carries a
codebook index and relies on the `repr_id` to identify the codebook; it is not a
quantization of the continuous payload.

## 3. Invariants

1. The payload is the only field consumed by the next module's forward pass.
2. `op_id` and `step` are already known to the runtime from the program; they add no
   task information.
3. `repr_id` and `compat` are hashes of public configuration, not of the state.
4. A module must reject a packet whose `version` or `repr_id` it does not support, setting
   `status = 2` (abstain) rather than guessing. The runtime records abstentions.
5. Payload bytes are measured by serializing the packet; theoretical bit counts are also
   reported for comparison.

## 4. Compatibility

Two modules are compatible if they share the same `repr_id` convention (shared codebook) or
if an adapter is registered for the ordered pair. The `compat` hash identifies the set of
module versions known to interoperate. Replacement is legal only for modules with a matching
`repr_id` or a registered adapter. Deliberately incompatible replacements set a different
`repr_id`; the runtime then reports a failure/abstention rate separately from wrong answers.

## 5. Digital vs analog

The baseline is analog FP32: the payload is a continuous vector and is passed unchanged.
The **digital interface** ablation snaps the payload to the nearest codebook entry after
every hop, which is a receiver-side operation (it does not compute the task). Quantization
to INT8/INT4 is also receiver-side. Noise injection models channel error. All three are
measured separately so that "compact" and "robust" are not conflated.

## 6. Explicit non-goals (v1)

No networking, no authentication, no encryption, no cross-device transport, no learned
routing, no variable-length payloads, no adaptive step budgets beyond the fixed field.
These are future work and are not claimed.
