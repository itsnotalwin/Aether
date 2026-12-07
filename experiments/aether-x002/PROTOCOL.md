# AETHER-X002 — binary packet protocol v2

Frozen 2026-12-07 with `EXPERIMENT-PLAN.md`, before any X002 training. Corrects the X001 v1
defects documented in `../aether-x001/AUDIT.md`: no deserialization existed, u8 counters
wrapped at 255, `repr_id` was a 16-bit hash, and payloads crossed as live tensors.

## Wire format (all integers little-endian)

```
offset  size  field
0       2     magic        b"AX"
2       1     version      u8, must be 2
3       1     status       u8: 0 ok, 1 degraded, 2 fail/abstain
4       4     repr_id      u32 CRC-32 of the emitting codebook bytes
8       4     op_id        u32 operation identifier
12      4     step         u32 step counter, 0-based (valid far beyond 255)
16      4     budget       u32 remaining computational budget at send time
20      4     payload_len  u32 payload bytes following the header
24      n     payload      encoding-dependent (below)
24+n    4     crc32        u32 CRC-32 over header+payload
```

Header = 24 bytes; total packet = 28 + payload_len bytes. `payload_len` must equal the actual
number of payload bytes before the CRC trailer; any mismatch is a hard rejection.

## Payload encodings (selected out-of-band per experiment condition, declared in results)

| encoding | payload | decode |
|---|---|---|
| `fp32` | ℓ×float32 little-endian | numpy frombuffer |
| `int8` | ℓ bytes signed + trailing float32 symmetric scale | scale · int8 |
| `int4` | ⌈ℓ/2⌉ bytes (two signed nibbles, low first, −7..7) + float32 scale | scale · nibble |
| `discrete` | 1 byte codebook index | receiver-local codebook row |

Empty payloads are rejected at encode time (`ValueError`) and at decode time
(`Reject("empty_payload")`). Quantization scale: `max|x|/127` (int8) or `max|x|/7` (int4),
floored at 1e-12, stored as the trailing 4 payload bytes.

## Receiver validation (explicit failure states)

A receiver must reject — returning `Reject` with status 2 (abstain), never guessing — on:
bad magic; unsupported version; truncated packet (shorter than header+trailer); `payload_len`
mismatch; CRC-32 mismatch (corrupted payload/header); empty payload; `repr_id` ≠ receiver-local
declared codebook id; `step` > `budget` (budget exhausted); unknown payload encoding for the
condition. `decode_packet` returns `(Packet, None)` on success or `(None, Reject)` on failure;
`Reject.reason` is a stable machine-readable string recorded in results.

## Boundary rule

The receiver reconstructs its input **exclusively from received bytes** and its own
independently initialized, declared codebook. No live tensor, hidden symbolic state, object
reference or unreported state crosses the boundary. In the separate-process harness the only
per-step channel is length-prefixed packet bytes on a pipe; the worker loads its weights and
codebook from files at startup. A header-only packet (header + CRC, empty payload) must be
rejected — it must never silently retain the sender's latent (X001 regression).

## Compatibility

Two modules interoperate iff their packets carry the **same `repr_id`** (identical codebook
bytes) or an explicitly declared, cost-counted alignment adapter is registered receiver-side.
Replacing a module never changes the receiver's declared codebook; a donor trained on a
different codebook produces a different `repr_id` and must abstain (or be adapted explicitly).
