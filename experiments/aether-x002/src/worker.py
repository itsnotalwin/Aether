"""Separate-process module worker: the genuine communication boundary.

The parent (driver) never shares tensors with this process. Per step it writes
one length-prefixed packet (``<I`` byte count + packet bytes, v2 wire format)
to this worker's stdin; the worker replies with one length-prefixed packet
carrying its output latent. All the worker knows arrives in bytes or was loaded
from its checkpoint file at startup (weights + declared codebook); no sender
object is reachable across the pipe.

Protocol per message: ``struct.pack("<I", n)`` followed by ``n`` packet bytes.
Exit codes: 0 clean EOF, 2 framing error, 1 internal error.
Rejects (bad CRC, repr mismatch, ...) are answered with a well-formed packet
with status=2 (FAIL) and a 1-byte payload naming the machine-readable reason
index, so the driver records an abstention instead of a wrong answer.
"""
from __future__ import annotations

import struct
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

REASONS = [
    "truncated_packet", "bad_magic", "unsupported_version", "invalid_status",
    "payload_length_mismatch", "crc_mismatch", "empty_payload", "repr_id_mismatch",
    "budget_exceeded", "unknown_encoding", "missing_codebook", "index_out_of_range",
    "invalid_scale", "invalid_op_id",
]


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


def main() -> int:
    import torch

    from codebook import nearest_code, repr_id_of
    from packet import (STATUS_FAIL, STATUS_OK, Reject, decode_packet,
                        decode_payload, encode_packet, encode_payload)
    from train2 import load_system

    if len(sys.argv) != 3:
        print("usage: worker.py <checkpoint.npz> --encoding fp32|int8|int4|discrete", file=sys.stderr)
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

    try:
        while True:
            (n,) = struct.unpack("<I", read_exact(stdin, 4))
            raw = read_exact(stdin, n)
            t0 = time.perf_counter()
            try:
                pkt = decode_packet(raw, expected_repr_id=expected_rid)
                if pkt.op_id >= len(modules):
                    raise Reject("invalid_op_id", f"op_id={pkt.op_id}, system has {len(modules)} modules")
                x = decode_payload(pkt.payload, encoding, dim, codebook=codebook)
                with torch.no_grad():
                    y = modules[pkt.op_id](torch.from_numpy(x.reshape(1, -1).astype(np.float32))).numpy()[0].astype(np.float64)
                # the reply's repr_id is this worker's declared codebook id
                reply_payload = encode_payload(y, encoding, codebook=codebook)
                reply = encode_packet(reply_payload, repr_id=expected_rid, op_id=pkt.op_id,
                                      step=pkt.step + 1, budget=pkt.budget, status=STATUS_OK)
                reason = None
            except Reject as r:
                reason = r.reason
                # best-effort fields for the abstention reply; defaults keep it well-formed
                op_id, step, budget = 0, 0, 0
                try:
                    _m, _v, _s, _r, op_id, step, budget, _l = struct.unpack_from("<2sBBIIIII", raw, 0) if len(raw) >= 24 else (None,) * 8
                except struct.error:
                    pass
                reply = encode_packet(bytes([REASONS.index(reason) if reason in REASONS else 0]),
                                      repr_id=expected_rid, op_id=int(op_id or 0),
                                      step=int(loop_step if loop_step is not None else 0) + 1, budget=int(budget or 0), status=STATUS_FAIL)
            write_frame(stdout, reply)
            # one-line diagnostic to stderr (never stdout: that is the byte channel)
            print(f"step={pkt.step if reason is None else '?'} op={pkt.op_id if reason is None else '?'} "
                  f"enc={encoding} reject={reason} ms={(time.perf_counter() - t0) * 1e3:.2f}", file=sys.stderr)
    except EOFError:
        return 0
    except (struct.error, OSError) as e:
        print(f"framing error: {e}", file=sys.stderr)
        return 2
    except Exception as e:  # internal worker failure must be loud, not silent
        print(f"worker internal error: {type(e).__name__}: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
