"""Codebooks with separated RNG streams (representation init != weight init).

X001 pinned codebooks by seed but left MLP weight init to the global torch RNG. X002 keeps
them in independent streams: `repr_seed` only ever builds codebooks, `weight_seed` only ever
initializes weights. `repr_id` is the full CRC-32 of the codebook bytes (32-bit, not 16-bit).
"""
from __future__ import annotations

import zlib

import numpy as np


def normalize_rows(c: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(c, axis=1, keepdims=True)
    n = np.maximum(n, 1e-12)
    return (c / n).astype(np.float64)


def random_codebook(n: int, d: int, repr_seed: int) -> np.ndarray:
    rng = np.random.default_rng(repr_seed)
    return normalize_rows(rng.standard_normal((n, d)))


def codebook_bytes(c: np.ndarray) -> bytes:
    return np.ascontiguousarray(c, dtype="<f4").tobytes()


def repr_id_of(c: np.ndarray) -> int:
    """Full 32-bit CRC-32 identity of a codebook (X001 used only the low 16 bits)."""
    return zlib.crc32(codebook_bytes(c)) & 0xFFFFFFFF


def nearest_code(c: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Cosine nearest-code decode for unit-norm codebook rows. x [B,d] -> indices [B]."""
    scores = np.asarray(x, dtype=np.float64) @ np.asarray(c, dtype=np.float64).T
    return np.argmax(scores, axis=1)


def shared_repr_seed(system_seed: int) -> int:
    """Canonical shared-codebook seed for a system seed (X001 scheme: 1000 + s)."""
    return 1000 + system_seed


def diff_repr_seed(system_seed: int) -> int:
    """Deliberately different codebook for the incompatible-replacement condition."""
    return 555000 + system_seed
