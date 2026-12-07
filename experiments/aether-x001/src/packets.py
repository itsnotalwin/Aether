"""Versioned latent packet: wire format, byte accounting and quantisation."""
from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field

import numpy as np

VERSION = 1
HEADER_FMT = "<BBHHBBB"  # version, status, repr_id, compat, op_id, step, budget
HEADER_BYTES = struct.calcsize(HEADER_FMT)  # 9

STATUS_OK = 0
STATUS_DEGRADED = 1
STATUS_FAIL = 2


@dataclass
class Packet:
    payload: np.ndarray
    repr_id: int = 0
    compat: int = 0
    op_id: int = 0
    step: int = 0
    budget: int = 0
    status: int = STATUS_OK
    version: int = VERSION

    def header(self) -> bytes:
        return struct.pack(
            HEADER_FMT,
            self.version & 0xFF,
            self.status & 0xFF,
            self.repr_id & 0xFFFF,
            self.compat & 0xFFFF,
            self.op_id & 0xFF,
            self.step & 0xFF,
            self.budget & 0xFF,
        )

    def serialize(self, fmt: str = "fp32", codebook: np.ndarray | None = None) -> bytes:
        head = self.header()
        x = np.asarray(self.payload, dtype=np.float64).reshape(-1)
        if fmt == "fp32":
            body = x.astype("<f4").tobytes()
        elif fmt == "int8":
            scale = float(np.max(np.abs(x))) / 127.0 if x.size else 1.0
            scale = max(scale, 1e-12)
            q = np.clip(np.rint(x / scale), -127, 127).astype(np.int8)
            body = q.tobytes() + struct.pack("<f", scale)
        elif fmt == "int4":
            scale = float(np.max(np.abs(x))) / 7.0 if x.size else 1.0
            scale = max(scale, 1e-12)
            q = np.clip(np.rint(x / scale), -7, 7).astype(np.int8)
            if q.size % 2:
                q = np.concatenate([q, np.zeros(1, dtype=np.int8)])
            packed = ((q[0::2] & 0x0F) | ((q[1::2] & 0x0F) << 4)).astype(np.uint8)
            body = packed.tobytes() + struct.pack("<f", scale)
        elif fmt == "discrete":
            if codebook is None:
                raise ValueError("discrete format requires a codebook")
            idx = int(np.argmax(codebook @ x))
            body = struct.pack("<B", idx)
        elif fmt == "header_only":
            body = b""
        else:
            raise ValueError(f"unknown format {fmt}")
        return head + body

    def bytes(self, fmt: str = "fp32", codebook: np.ndarray | None = None) -> int:
        return len(self.serialize(fmt, codebook))


def payload_bytes(d: int, fmt: str, n_states: int | None = None) -> dict:
    """Theoretical and actual payload sizes for one packet (excluding header)."""
    if fmt == "fp32":
        actual = 4 * d
    elif fmt == "int8":
        actual = d + 4
    elif fmt == "int4":
        actual = math.ceil(d / 2) + 4
    elif fmt == "discrete":
        actual = 1
    elif fmt == "header_only":
        actual = 0
    else:
        raise ValueError(fmt)
    theory_bits = {
        "fp32": 32 * d,
        "int8": 8 * d,
        "int4": 4 * d,
        "discrete": math.ceil(math.log2(n_states)) if n_states else 1,
        "header_only": 0,
    }[fmt]
    return {"format": fmt, "payload_bytes": int(actual), "payload_bits_theory": int(theory_bits),
            "header_bytes": HEADER_BYTES, "total_bytes": int(actual + HEADER_BYTES)}


def quantize_dequantize(x: np.ndarray, fmt: str, codebook: np.ndarray | None = None) -> np.ndarray:
    """Simulate the receiver-side effect of a payload format on the tensor."""
    x = np.asarray(x, dtype=np.float64)
    if fmt in ("fp32", "header_only"):
        return x
    if fmt == "discrete":
        if codebook is None:
            raise ValueError("discrete format requires a codebook")
        idx = np.argmax(x @ codebook.T, axis=1)
        return codebook[idx]
    scale = np.max(np.abs(x), axis=1, keepdims=True) / (127.0 if fmt == "int8" else 7.0)
    scale = np.maximum(scale, 1e-12)
    levels = 127 if fmt == "int8" else 7
    q = np.clip(np.rint(x / scale), -levels, levels)
    return q * scale
