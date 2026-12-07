"""Codebooks (latent alphabets) and nearest-code decoding."""
from __future__ import annotations

import zlib

import numpy as np


def normalize_rows(c: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(c, axis=1, keepdims=True)
    n = np.maximum(n, 1e-12)
    return (c / n).astype(np.float64)


def random_codebook(n: int, d: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return normalize_rows(rng.standard_normal((n, d)))


def ring_codebook(n: int, d: int) -> np.ndarray:
    """Smooth circular embedding: harmonics of the state index, unit-normalised."""
    s = np.arange(n, dtype=np.float64)
    cols = []
    k = 1
    while len(cols) < d:
        cols.append(np.cos(2.0 * np.pi * k * s / n))
        if len(cols) < d:
            cols.append(np.sin(2.0 * np.pi * k * s / n))
        k += 1
    return normalize_rows(np.stack(cols[:d], axis=1))


def random_orthogonal(d: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.standard_normal((d, d)))
    signs = np.sign(np.diag(r))
    signs[signs == 0] = 1.0
    return (q * signs).astype(np.float64)


def codebook_id(c: np.ndarray) -> int:
    """16-bit identity hash of a codec, used in the packet header."""
    return int(zlib.crc32(np.ascontiguousarray(c, dtype=np.float32).tobytes()) & 0xFFFF)


def nearest_code(c: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Cosine nearest-code decode. c [N,d] unit norm, x [B,d] -> indices [B]."""
    scores = np.asarray(x, dtype=np.float64) @ np.asarray(c, dtype=np.float64).T
    return np.argmax(scores, axis=1)
