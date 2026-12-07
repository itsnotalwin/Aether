"""X003 packet layer: X002 v2 wire format + frame limits + counter validation.

The wire format is unchanged from X002 `packet.py` (copied forward verbatim
as the base codec): 24-byte little-endian header `<2sBBIIIII`, payload,
4-byte CRC-32 trailer over header+payload. X003 adds, per PROTOCOL3.md:

- `MAX_FRAME_BYTES` frame-size limit (declared length checked *before* the
  body is read; encoders refuse oversized payloads);
- counter validation (`op_id`/`step`/`budget` u32 ranges and
  `step <= budget`) enforced at encode time via `encode_packet3`;
- bidirectional byte accounting helpers (`packet_bytes`, `frame_bytes`,
  `round_trip_bytes`) so request+reply costs are never conflated with
  one-way packet sizes;
- `storage_bytes()` — actual dtype-aware storage accounting (fix A7).

CRC-32 detects accidental corruption only; it is not authentication.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from packet import (  # noqa: E402,F401  (re-exported base codec)
    ENCODINGS, HEADER_BYTES, MAGIC, STATUS_DEGRADED, STATUS_FAIL, STATUS_OK,
    TRAILER_BYTES, VERSION, Packet, Reject, decode_packet, decode_payload,
    encode_packet, encode_payload, payload_size, validate_packet,
)
from reasons import REASONS, reason_index, reason_name  # noqa: E402,F401

U32_MAX = 0xFFFFFFFF
FRAME_PREFIX_BYTES = 4          # <I length prefix on the pipe, each direction
PACKET_OVERHEAD_BYTES = HEADER_BYTES + TRAILER_BYTES  # 28
MAX_FRAME_BYTES = 1_048_576     # 1 MiB declared-frame ceiling (fix A9)
MAX_PAYLOAD_BYTES = MAX_FRAME_BYTES - PACKET_OVERHEAD_BYTES - FRAME_PREFIX_BYTES
REQUEST_TIMEOUT_S = 30.0        # bounded worker reply deadline (fix A9)


def packet_bytes(payload_len: int) -> int:
    """One-way packet size: header + payload + CRC trailer."""
    return PACKET_OVERHEAD_BYTES + int(payload_len)


def frame_bytes(payload_len: int) -> int:
    """Bytes on the pipe for one direction: framing prefix + packet."""
    return FRAME_PREFIX_BYTES + packet_bytes(payload_len)


def round_trip_bytes(request_payload_len: int, reply_payload_len: int) -> int:
    """Complete hop cost: request frame + reply frame, prefixes included."""
    return frame_bytes(request_payload_len) + frame_bytes(reply_payload_len)


def storage_bytes(array) -> int:
    """Actual storage of an array-like tensor, from its real dtype (fix A7)."""
    return int(np.asarray(array).nbytes)


def validate_counters(op_id: int, step: int, budget: int) -> None:
    """u32 range + step<=budget validation, raised as ValueError at encode."""
    for name, v in (("op_id", op_id), ("step", step), ("budget", budget)):
        if not (0 <= int(v) <= U32_MAX):
            raise ValueError(f"{name}={v!r} outside u32 range [0, {U32_MAX}]")
    if int(step) > int(budget):
        raise ValueError(f"step={step} > budget={budget} (counter validation)")


def encode_packet3(payload: bytes, *, repr_id: int, op_id: int, step: int, budget: int,
                   status: int = STATUS_OK, version: int = VERSION) -> bytes:
    """Encode with X003 limits: non-empty payload, counter validation, frame cap."""
    payload = bytes(payload)
    if len(payload) == 0:
        raise ValueError("empty payload refused at encode (header-only packets are invalid)")
    if len(payload) > MAX_PAYLOAD_BYTES:
        raise ValueError(
            f"payload {len(payload)} bytes exceeds frame limit "
            f"(max payload {MAX_PAYLOAD_BYTES} under MAX_FRAME_BYTES={MAX_FRAME_BYTES})")
    validate_counters(op_id, step, budget)
    return encode_packet(payload, repr_id=repr_id, op_id=op_id, step=step,
                         budget=budget, status=status, version=version)


def check_frame_length(declared: int) -> None:
    """Reject an over-limit declared frame length before reading its body."""
    if int(declared) < 0 or int(declared) > MAX_FRAME_BYTES:
        raise Reject("frame_too_large",
                     f"declared frame {declared} bytes outside [0, {MAX_FRAME_BYTES}]")


__all__ = [
    "REASONS", "reason_index", "reason_name",
    "ENCODINGS", "HEADER_BYTES", "MAGIC", "STATUS_DEGRADED", "STATUS_FAIL",
    "STATUS_OK", "TRAILER_BYTES", "VERSION", "Packet", "Reject",
    "decode_packet", "decode_payload", "encode_packet", "encode_payload",
    "payload_size", "validate_packet",
    "U32_MAX", "FRAME_PREFIX_BYTES", "PACKET_OVERHEAD_BYTES",
    "MAX_FRAME_BYTES", "MAX_PAYLOAD_BYTES", "REQUEST_TIMEOUT_S",
    "packet_bytes", "frame_bytes", "round_trip_bytes", "storage_bytes",
    "validate_counters", "encode_packet3", "check_frame_length",
]
