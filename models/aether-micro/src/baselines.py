"""Empirical unigram and smoothed bigram byte baselines (fit on train only)."""
from __future__ import annotations

import math

import numpy as np


class UnigramModel:
    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self.counts = np.zeros(256, dtype=np.float64)

    def fit(self, data: bytes) -> "UnigramModel":
        arr = np.frombuffer(data, dtype=np.uint8)
        self.counts = np.bincount(arr, minlength=256).astype(np.float64)
        return self

    def probs(self) -> np.ndarray:
        p = (self.counts + self.alpha) / (self.counts.sum() + 256 * self.alpha)
        return p

    def evaluate(self, data: bytes) -> dict:
        arr = np.frombuffer(data, dtype=np.uint8).astype(np.int64)
        logp = np.log(self.probs())
        nll = -float(logp[arr].mean())
        pred = int(np.argmax(logp))
        acc = float((arr == pred).mean())
        return {
            "loss_nats_per_byte": nll,
            "bits_per_byte": nll / math.log(2),
            "next_byte_accuracy": acc,
            "n_bytes": int(len(arr)),
        }


class BigramModel:
    def __init__(self, alpha: float = 0.1):
        self.alpha = alpha
        self.counts = np.zeros((256, 256), dtype=np.float64)

    def fit(self, data: bytes) -> "BigramModel":
        arr = np.frombuffer(data, dtype=np.uint8).astype(np.int64)
        np.add.at(self.counts, (arr[:-1], arr[1:]), 1.0)
        return self

    def log_probs(self) -> np.ndarray:
        p = (self.counts + self.alpha) / (
            self.counts.sum(axis=1, keepdims=True) + 256 * self.alpha
        )
        return np.log(p)

    def evaluate(self, data: bytes) -> dict:
        arr = np.frombuffer(data, dtype=np.uint8).astype(np.int64)
        logp = self.log_probs()
        ctx, nxt = arr[:-1], arr[1:]
        chosen = logp[ctx, nxt]
        nll = -float(chosen.mean())
        pred = np.argmax(logp, axis=1)[ctx]
        acc = float((pred == nxt).mean())
        return {
            "loss_nats_per_byte": nll,
            "bits_per_byte": nll / math.log(2),
            "next_byte_accuracy": acc,
            "n_bytes": int(len(nxt)),
        }
