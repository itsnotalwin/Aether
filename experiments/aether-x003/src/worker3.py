"""Separate-process module worker (X003): the genuine communication boundary.

Per step the driver writes one length-prefixed frame (`<I` byte count +
v2 packet bytes) to this worker's stdin; the worker replies with one framed
packet carrying its output latent, or a well-formed FAIL packet (1-byte
payload = index into `reasons.REASONS`) when it rejects the request. The
worker then **stays alive** for the next request — controlled rejection is
not a crash.

Phase A fixes vs the X002 worker:
- A1: the rejection handler no longer references the undefined `loop_step`.
  The reply's step is derived from the *parsed header fields* best-effort
  (or 0 when the packet is too short to parse), incremented by exactly 1.
- A2: `REASONS` is imported from `reasons.py` (module top), not defined
  after main execution.
- A9: declared frame lengths are capped by `packet3.MAX_FRAME_BYTES`
  before the body is read; an over-limit frame is answered with a FAIL
  reply (`frame_too_large`) and the connection state is discarded (the
  process exits 2 — a frame that big means the stream is desynchronized
  and continuing would corrupt every later reply).

Exit codes: 0 clean EOF, 2 framing/frame-limit error, 1 internal error.
Diagnostics go to stderr only; stdout is the byte channel.
"""
from __future__ import annotations

import struct
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from packet3 import (  # noqa: E402
    MAX_FRAME_BYTES, STATUS_FAIL, STATUS_OK, Reject, check_frame_length,
    decode_packet, decode_payload, encode_packet3, encode_payload, reason_index,
)


def read_exact(stream, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            raise EOFError(f"pipe closed after {len(buf)}/{n} bytes")
        buf.extend(chunk)
    return bytes(buf)


def write_frame(stream, data: bytes) -> None:
    stream.write(struct.pack("<I", len(data)) + data)
    stream.flush()


def _best_effort_header(raw: bytes) -> tuple[int, int, int]:
    """(op_id, step, budget) parsed tolerantly from a possibly-malformed packet."""
    if len(raw) >= 24:
        try:
            _magic, _ver, _st, _rid, op_id, step, budget, _plen = struct.unpack_from(
                "<2sBBIIIII", raw, 0)
            return int(op_id), int(step), int(budget)
        except struct.error:
            pass
    return 0, 0, 0


def main() -> int:
    import torch

    from codebook import repr_id_of
    from train2 import load_system

    if len(sys.argv) != 3:
        print("usage: worker3.py <checkpoint.npz> --encoding fp32|int8|int4|discrete",
              file=sys.stderr)
        return 2
    ckpt = Path(sys.argv[1])
    encoding = sys.argv[2].split("=")[-1] if "=" in sys.argv[1] or sys.argv[2].startswith("--") else sys.argv[2]
    if encoding not in ("fp32", "int8", "int4", "discrete"):
        print(f"unknown encoding {encoding!r}", file=sys.stderr)
        return 2

    modules, codebook, meta = load_system(ckpt)
    dim = codebook.shape[1]
    expected_rid = repr_id_of(codebook)
    stdin, stdout = sys.stdin.buffer, sys.stdout.buffer

    while True:
        try:
            (n,) = struct.unpack("<I", read_exact(stdin, 4))
        except EOFError:
            return 0
        except struct.error as e:
            print(f"framing error: {e}", file=sys.stderr)
            return 2
        # A9: cap the declared frame BEFORE reading its body.
        try:
            check_frame_length(n)
        except Reject as r:
            print(f"frame too large: declared={n} > max={MAX_FRAME_BYTES}", file=sys.stderr)
            reply = encode_packet3(bytes([reason_index(r.reason)]), repr_id=expected_rid,
                                   op_id=0, step=1, budget=1, status=STATUS_FAIL)
            write_frame(stdout, reply)
            return 2  # stream desynchronized; do not continue on a corrupt frame
        try:
            raw = read_exact(stdin, n)
        except EOFError:
            return 0
        t0 = time.perf_counter()
        reason = None
        diag_step, diag_op = "?", "?"
        try:
            pkt = decode_packet(raw, expected_repr_id=expected_rid)
            if pkt.op_id >= len(modules):
                raise Reject("invalid_op_id",
                             f"op_id={pkt.op_id}, system has {len(modules)} modules")
            x = decode_payload(pkt.payload, encoding, dim, codebook=codebook)
            with torch.no_grad():
                y = modules[pkt.op_id](
                    torch.from_numpy(x.reshape(1, -1).astype(np.float32))
                ).numpy()[0].astype(np.float64)
            reply_payload = encode_payload(y, encoding, codebook=codebook)
            reply = encode_packet3(reply_payload, repr_id=expected_rid, op_id=pkt.op_id,
                                   step=pkt.step + 1, budget=pkt.budget, status=STATUS_OK)
            diag_step, diag_op = pkt.step, pkt.op_id
        except Reject as r:
            reason = r.reason
            # A1 fix: step/op/budget come from the tolerantly parsed header —
            # no undefined loop variable is ever referenced.
            op_id, step, budget = _best_effort_header(raw)
            reply_step = step + 1
            reply_budget = max(budget, reply_step)  # keep the FAIL packet itself valid
            reply = encode_packet3(bytes([reason_index(reason)]), repr_id=expected_rid,
                                   op_id=op_id, step=reply_step, budget=reply_budget,
                                   status=STATUS_FAIL)
            diag_step, diag_op = step, op_id
        except Exception as e:  # internal worker failure must be loud, not silent
            print(f"worker internal error: {type(e).__name__}: {e}", file=sys.stderr)
            return 1
        write_frame(stdout, reply)
        print(f"step={diag_step} op={diag_op} enc={encoding} reject={reason} "
              f"ms={(time.perf_counter() - t0) * 1e3:.2f}", file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
