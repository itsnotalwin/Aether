"""AETHER-X002 binary packet protocol v2 - the only communication boundary.

Frozen wire format (see PROTOCOL.md): 24-byte little-endian header
<2sBBIIIII (magic AX, version u8=2, status u8, repr_id u32 full CRC-32,
op_id u32, step u32, budget u32, payload_len u32), payload, 4-byte CRC-32 trailer
over header+payload. Counters are u32: X001's u8 wrap at 255 cannot recur.

Boundary rule: the receiver reconstructs solely from packet bytes plus its own
declared local resources (codebook / encoding). decode_packet raises
Reject with a stable machine-readable reason; validate_packet is the
non-raising form returning (Packet, None) or (None, Reject). Empty
payloads are rejected at encode (ValueError) and decode (Reject).
"""
from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass

import numpy as np

MAGIC = b"AX"
VERSION = 2
STATUS_OK = 0
STATUS_DEGRADED = 1
STATUS_FAIL = 2

HEADER_STRUCT = struct.Struct("<2sBBIIIII")
HEADER_BYTES = HEADER_STRUCT.size  # 24
TRAILER_BYTES = 4
U32_MAX = 0xFFFFFFFF

ENCODINGS = ("fp32", "int8", "int4", "discrete")

__all__ = [
    "MAGIC", "VERSION", "STATUS_OK", "STATUS_DEGRADED", "STATUS_FAIL",
    "HEADER_BYTES", "TRAILER_BYTES", "ENCODINGS",
    "Reject", "Packet",
    "encode_packet", "decode_packet", "validate_packet",
    "payload_size", "encode_payload", "decode_payload",
]


class Reject(Exception):
    """Explicit receiver rejection. reason is a stable machine-readable string."""

    def __init__(self, reason: str, detail: str = ""):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason
        self.detail = detail
        self.status = STATUS_FAIL


@dataclass(frozen=True)
class Packet:
    version: int
    status: int
    repr_id: int
    op_id: int
    step: int
    budget: int
    payload: bytes


def _check_u32(name: str, value: int) -> int:
    v = int(value)
    if not (0 <= v <= U32_MAX):
        raise ValueError(f"{name}={value!r} outside u32 range [0, {U32_MAX}]")
    return v


def encode_packet(payload: bytes, *, repr_id: int, op_id: int, step: int, budget: int,
                  status: int = STATUS_OK, version: int = VERSION) -> bytes:
    """Serialize header+payload+CRC. Empty payloads and u32 overflow are hard errors."""
    payload = bytes(payload)
    if len(payload) == 0:
        raise ValueError("empty payload refused at encode (header-only packets are invalid)")
    if int(status) not in (STATUS_OK, STATUS_DEGRADED, STATUS_FAIL):
        raise ValueError(f"status={status!r} not in (0, 1, 2)")
    if not (0 <= int(version) <= 255):
        raise ValueError(f"version={version!r} outside u8 range")
    header = HEADER_STRUCT.pack(
        MAGIC, int(version), int(status),
        _check_u32("repr_id", repr_id), _check_u32("op_id", op_id),
        _check_u32("step", step), _check_u32("budget", budget),
        _check_u32("payload_len", len(payload)),
    )
    crc = zlib.crc32(header + payload) & 0xFFFFFFFF
    return header + payload + struct.pack("<I", crc)


def decode_packet(data: bytes, *, expected_repr_id: int | None = None) -> Packet:
    data = bytes(data)
    if len(data) < HEADER_BYTES + TRAILER_BYTES:
        raise Reject("truncated_packet", f"{len(data)} bytes < header+trailer ({HEADER_BYTES + TRAILER_BYTES})")
    magic, version, status, repr_id, op_id, step, budget, payload_len = HEADER_STRUCT.unpack_from(data, 0)
    if magic != MAGIC:
        raise Reject("bad_magic", f"magic={magic!r}, expected {MAGIC!r}")
    if version != VERSION:
        raise Reject("unsupported_version", f"version={version}, protocol is v{VERSION}")
    if status not in (STATUS_OK, STATUS_DEGRADED, STATUS_FAIL):
        raise Reject("invalid_status", f"status={status}")
    actual = len(data) - HEADER_BYTES - TRAILER_BYTES
    if payload_len != actual:
        raise Reject("payload_length_mismatch",
                     f"header declares {payload_len} payload bytes, packet carries {actual}")
    body, trailer = data[:-TRAILER_BYTES], data[-TRAILER_BYTES:]
    (crc_stored,) = struct.unpack("<I", trailer)
    if (zlib.crc32(body) & 0xFFFFFFFF) != crc_stored:
        raise Reject("crc_mismatch", "CRC-32 over header+payload does not match trailer")
    if payload_len == 0:
        raise Reject("empty_payload", "header-only packet carries no representation")
    if expected_repr_id is not None and repr_id != int(expected_repr_id):
        raise Reject("repr_id_mismatch",
                     f"packet repr_id={repr_id:#010x}, receiver declared {int(expected_repr_id):#010x}")
    if step > budget:
        raise Reject("budget_exceeded", f"step={step} > budget={budget}")
    payload = data[HEADER_BYTES:HEADER_BYTES + payload_len]
    return Packet(version=version, status=status, repr_id=repr_id, op_id=op_id,
                  step=step, budget=budget, payload=payload)


def validate_packet(data: bytes, *, expected_repr_id: int | None = None) -> tuple[Packet | None, Reject | None]:
    try:
        return decode_packet(data, expected_repr_id=expected_repr_id), None
    except Reject as r:
        return None, r


def payload_size(dim: int, encoding: str) -> int:
    dim = int(dim)
    if encoding == "fp32":
        return 4 * dim
    if encoding == "int8":
        return dim + 4
    if encoding == "int4":
        return (dim + 1) // 2 + 4
    if encoding == "discrete":
        return 1
    raise ValueError(f"unknown encoding {encoding!r}; expected one of {ENCODINGS}")


def _quant_scale(x: np.ndarray, levels: int) -> float:
    m = float(np.max(np.abs(x))) if x.size else 0.0
    return max(m / levels, 1e-12)


def encode_payload(x: np.ndarray, encoding: str, *, codebook: np.ndarray | None = None) -> bytes:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    if encoding == "fp32":
        return np.ascontiguousarray(x, dtype="<f4").tobytes()
    if encoding == "int8":
        scale = _quant_scale(x, 127)
        q = np.clip(np.rint(x / scale), -127, 127).astype("<i1")
        return q.tobytes() + struct.pack("<f", scale)
    if encoding == "int4":
        scale = _quant_scale(x, 7)
        q = np.clip(np.rint(x / scale), -7, 7).astype(np.int64)
        nib = (q & 0xF).astype(np.uint8)
        if nib.size % 2:
            nib = np.concatenate([nib, np.zeros(1, dtype=np.uint8)])
        packed = (nib[0::2] | (nib[1::2] << 4)).astype(np.uint8)
        return packed.tobytes() + struct.pack("<f", scale)
    if encoding == "discrete":
        if codebook is None:
            raise ValueError("discrete encoding requires the sender codebook")
        cb = np.asarray(codebook, dtype=np.float64)
        idx = int(np.argmax(cb @ x))
        if idx > 255:
            raise ValueError(f"codebook index {idx} exceeds 1-byte discrete payload")
        return struct.pack("<B", idx)
    raise ValueError(f"unknown encoding {encoding!r}; expected one of {ENCODINGS}")


def decode_payload(payload: bytes, encoding: str, dim: int, *, codebook: np.ndarray | None = None) -> np.ndarray:
    payload = bytes(payload)
    if len(payload) == 0:
        raise Reject("empty_payload", "no payload bytes to reconstruct from")
    dim = int(dim)
    if encoding == "fp32":
        if len(payload) != 4 * dim:
            raise Reject("payload_length_mismatch", f"fp32 dim={dim} needs {4 * dim} bytes, got {len(payload)}")
        return np.frombuffer(payload, dtype="<f4").astype(np.float64)
    if encoding == "int8":
        if len(payload) != dim + 4:
            raise Reject("payload_length_mismatch", f"int8 dim={dim} needs {dim + 4} bytes, got {len(payload)}")
        (scale,) = struct.unpack_from("<f", payload, dim)
        if not np.isfinite(scale) or scale <= 0:
            raise Reject("invalid_scale", f"int8 scale={scale}")
        return np.frombuffer(payload[:dim], dtype="<i1").astype(np.float64) * float(scale)
    if encoding == "int4":
        nbytes = (dim + 1) // 2
        if len(payload) != nbytes + 4:
            raise Reject("payload_length_mismatch", f"int4 dim={dim} needs {nbytes + 4} bytes, got {len(payload)}")
        (scale,) = struct.unpack_from("<f", payload, nbytes)
        if not np.isfinite(scale) or scale <= 0:
            raise Reject("invalid_scale", f"int4 scale={scale}")
        raw = np.frombuffer(payload[:nbytes], dtype=np.uint8).astype(np.int64)
        nib = np.empty(raw.size * 2, dtype=np.int64)
        nib[0::2] = raw & 0xF
        nib[1::2] = (raw >> 4) & 0xF
        nib = np.where(nib >= 8, nib - 16, nib)
        return nib[:dim].astype(np.float64) * float(scale)
    if encoding == "discrete":
        if len(payload) != 1:
            raise Reject("payload_length_mismatch", f"discrete needs 1 byte, got {len(payload)}")
        if codebook is None:
            raise Reject("missing_codebook", "discrete decode requires the receiver-local declared codebook")
        cb = np.asarray(codebook, dtype=np.float64)
        idx = payload[0]
        if idx >= cb.shape[0]:
            raise Reject("index_out_of_range", f"index {idx} >= codebook size {cb.shape[0]}")
        return cb[idx].astype(np.float64).copy()
    raise Reject("unknown_encoding", f"encoding={encoding!r}; expected one of {ENCODINGS}")
