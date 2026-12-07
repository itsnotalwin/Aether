"""X003 bytes-only chain driver: bidirectional accounting + bounded timeouts.

The driver never shares tensors with the worker process. Per hop it sends
one framed packet and reads one framed reply. Accounting (fix A5/A6):
every hop returns `request_bytes` and `reply_bytes` **including** the
4-byte `<I` framing prefix in each direction, plus
`round_trip_bytes = request + reply`. One-way packet sizes are available
separately via `packet3.packet_bytes`; they are never reported as the
complete communication cost.

A9: each request has a wall-clock deadline (`REQUEST_TIMEOUT_S`); on
expiry the worker is killed and the hop is recorded as a `worker_timeout`
failure. A FAIL reply is decoded and recorded as an abstention carrying
its machine-readable reason — the chain stops there (no guessing).
"""
from __future__ import annotations

import struct
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from codebook import repr_id_of  # noqa: E402
from packet3 import (  # noqa: E402
    FRAME_PREFIX_BYTES, MAX_FRAME_BYTES, REQUEST_TIMEOUT_S, STATUS_FAIL,
    Reject, decode_packet, decode_payload, reason_name,
)

SRC = Path(__file__).resolve().parent


class WorkerTimeout(Exception):
    pass


class WorkerClient:
    """One worker subprocess; `step()` is one framed request/reply round trip."""

    def __init__(self, ckpt, encoding: str, *, timeout_s: float = REQUEST_TIMEOUT_S,
                 worker_script: str = "worker3.py"):
        self.encoding = encoding
        self.timeout_s = float(timeout_s)
        self.proc = subprocess.Popen(
            [sys.executable, "-u", str(SRC / worker_script), str(ckpt),
             f"--encoding={encoding}"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL)

    def _read_exact_deadline(self, n: int, deadline: float) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            if time.monotonic() > deadline:
                raise WorkerTimeout(f"worker exceeded {self.timeout_s}s deadline")
            chunk = self.proc.stdout.read(n - len(buf))
            if not chunk:
                raise EOFError("worker closed pipe")
            buf.extend(chunk)
        return bytes(buf)

    def step(self, wire: bytes) -> bytes:
        """Send one packet; return the raw reply packet bytes (frame stripped)."""
        deadline = time.monotonic() + self.timeout_s
        try:
            self.proc.stdin.write(struct.pack("<I", len(wire)) + wire)
            self.proc.stdin.flush()
            (n,) = struct.unpack("<I", self._read_exact_deadline(4, deadline))
            if n > MAX_FRAME_BYTES:
                raise Reject("frame_too_large", f"worker reply declares {n} bytes")
            return self._read_exact_deadline(n, deadline)
        except WorkerTimeout:
            self.kill()
            raise

    def kill(self) -> None:
        try:
            if self.proc.stdin:
                self.proc.stdin.close()
        except Exception:
            pass
        try:
            self.proc.kill()
        except Exception:
            pass

    def close(self) -> int:
        try:
            if self.proc.stdin:
                self.proc.stdin.close()
        except Exception:
            pass
        return self.proc.wait(timeout=60)

    def alive(self) -> bool:
        return self.proc.poll() is None


def hop_bytes(request_packet: bytes, reply_packet: bytes | None) -> dict:
    """Actual transferred bytes for one hop, both framing prefixes included."""
    req = FRAME_PREFIX_BYTES + len(request_packet)
    rep = (FRAME_PREFIX_BYTES + len(reply_packet)) if reply_packet is not None else 0
    return {"request_bytes": req, "reply_bytes": rep, "round_trip_bytes": req + rep}


def decode_reply(codebook: np.ndarray, reply_raw: bytes, encoding: str, dim: int):
    """Decode a worker reply. Returns (y_vector_or_None, reject_reason_or_None)."""
    pkt = decode_packet(reply_raw, expected_repr_id=repr_id_of(codebook))
    if pkt.status == STATUS_FAIL:
        idx = pkt.payload[0] if pkt.payload else -1
        return None, reason_name(idx)
    y = decode_payload(pkt.payload, encoding, dim, codebook=codebook)
    return y, None
