# AETHER-X003 — PROTOCOL3 (deltas from X002 v2)

X002 `PROTOCOL.md` (wire format v2: 24-byte `<2sBBIIIII` header, payload,
4-byte CRC-32 trailer over header+payload) remains the base format. X003
changes **behavior and accounting**, not the wire layout:

1. **Frame-size limit.** Receivers reject any frame whose declared length
   exceeds `MAX_FRAME_BYTES = 1_048_576` (1 MiB) before reading the body,
   with reason `frame_too_large`. Encoders refuse payloads that would
   exceed it.
2. **Counter validation.** `op_id`, `step`, `budget` must fit u32 and
   satisfy `step <= budget` at encode time (ValueError) and at worker
   receive time (Reject `budget_exceeded` / `invalid_op_id`). The worker
   additionally rejects `op_id >= n_modules`.
3. **Bounded worker timeouts.** Every client request has a deadline
   (`REQUEST_TIMEOUT_S = 30.0` default): a worker that does not reply in
   time is killed and the step recorded as a timeout failure, never a hang.
4. **Bidirectional byte accounting.** Every hop records
   `request_bytes = 4 + len(request_packet)` and
   `reply_bytes = 4 + len(reply_packet)` (the 4s are the `<I` framing
   prefixes). One-way packet size (`28 + payload`) is reported separately
   from the complete round-trip cost. Rejected hops count the bytes
   actually transferred.
5. **Storage accounting.** Codebook/adapter/model storage is computed from
   actual array dtype and `nbytes` (e.g. a float64 32×16 codebook is
   4096 bytes; the same table in float32 is 2048). No assumed dtype.
6. **CRC-32 scope.** CRC-32 here detects accidental corruption (bit flips,
   truncation artifacts that pass length checks). It provides **no
   authentication and no integrity against a deliberate adversary** — any
   sender can compute a valid CRC. Provenance claims must never rest on it.
7. **Rejection reasons** live in `src/reasons.py` (single module-top table,
   shared by worker and drivers): truncated_packet, bad_magic,
   unsupported_version, invalid_status, payload_length_mismatch,
   crc_mismatch, empty_payload, repr_id_mismatch, budget_exceeded,
   unknown_encoding, missing_codebook, index_out_of_range, invalid_scale,
   invalid_op_id, frame_too_large, worker_timeout.

Everything else (magic `AX`, version 2, statuses, payload encodings
fp32/int8/int4/discrete, empty-payload refusal, repr_id equality rule)
is inherited unchanged from X002 v2.
