"""Statistical byte baselines for AETHER-M002 (fit on training data only).

Unigram, bigram, trigram with additive smoothing, plus an interpolated
n-gram (trigram/bigram/unigram mixture) whose weights are frozen in config.
Evaluation reports loss/BPB/accuracy plus per-context-length BPB hooks used
by the context evaluation.
"""
from __future__ import annotations

import math

import numpy as np


def _metrics_from_nll(nll_sum: float, n: int, correct: int) -> dict:
    nll = nll_sum / max(n, 1)
    return {
        "loss_nats_per_byte": nll,
        "bits_per_byte": nll / math.log(2),
        "next_byte_accuracy": correct / max(n, 1),
        "n_bytes": int(n),
    }


class UnigramModel:
    def __init__(self, alpha: float = 1.0):
        self.alpha = float(alpha)
        self.counts = np.zeros(256, dtype=np.float64)

    def fit(self, data: bytes) -> "UnigramModel":
        arr = np.frombuffer(data, dtype=np.uint8)
        self.counts = np.bincount(arr, minlength=256).astype(np.float64)
        return self

    def log_probs(self) -> np.ndarray:
        p = (self.counts + self.alpha) / (self.counts.sum() + 256 * self.alpha)
        return np.log(p)

    def evaluate(self, data: bytes) -> dict:
        arr = np.frombuffer(data, dtype=np.uint8).astype(np.int64)
        logp = self.log_probs()
        nll = -float(logp[arr].mean())
        pred = int(np.argmax(logp))
        return _metrics_from_nll(nll * len(arr), len(arr), int((arr == pred).sum()))

    def evaluate_chunked(self, data: bytes, chunk: int = 100_000) -> dict:
        return self.evaluate(data)


class NgramModel:
    """Order-n (n=2 bigram, n=3 trigram) additive-smoothed model."""

    def __init__(self, order: int = 2, alpha: float = 0.1):
        self.order = int(order)
        self.alpha = float(alpha)
        shape = (256,) * self.order
        self.counts = np.zeros(shape, dtype=np.float64)

    def fit(self, data: bytes) -> "NgramModel":
        arr = np.frombuffer(data, dtype=np.uint8).astype(np.int64)
        if len(arr) <= self.order:
            return self
        idx = tuple(arr[i: len(arr) - self.order + 1 + i] for i in range(self.order))
        np.add.at(self.counts, idx, 1.0)
        return self

    def log_probs(self) -> np.ndarray:
        ctx_axes = tuple(range(self.order - 1))
        denom = self.counts.sum(axis=-1, keepdims=True)
        p = (self.counts + self.alpha) / (denom + 256 * self.alpha)
        return np.log(p)

    def evaluate(self, data: bytes) -> dict:
        arr = np.frombuffer(data, dtype=np.uint8).astype(np.int64)
        logp = self.log_probs()
        n = self.order
        ctx = tuple(arr[i: len(arr) - n + 1 + i] for i in range(n - 1))
        nxt = arr[n - 1:]
        chosen = logp[ctx + (nxt,)] if n > 1 else logp[nxt]
        pred = np.argmax(logp, axis=-1)
        preds = pred[ctx] if n > 1 else pred
        nll_sum = -float(chosen.sum())
        correct = int((preds == nxt).sum())
        return _metrics_from_nll(nll_sum, len(nxt), correct)

    def evaluate_chunked(self, data: bytes, chunk: int = 100_000) -> dict:
        """Memory-bounded evaluation of long byte strings (M003 addition)."""
        arr = np.frombuffer(data, dtype=np.uint8).astype(np.int64)
        n = self.order
        if len(arr) <= n:
            return _metrics_from_nll(0.0, 0, 0)
        logp = self.log_probs()
        total_nll = 0.0
        correct = 0
        total = 0
        start = 0
        while start < len(arr) - n:
            end = min(len(arr) - n, start + chunk)
            ctx = tuple(arr[start + i:end + i] for i in range(n - 1))
            nxt = arr[start + n - 1:end + n - 1]
            chosen = logp[ctx + (nxt,)] if n > 1 else logp[nxt]
            preds = np.argmax(logp[ctx] if n > 1 else logp, axis=-1)
            total_nll += -float(chosen.sum())
            correct += int((preds == nxt).sum())
            total += len(nxt)
            start = end
        return _metrics_from_nll(total_nll, total, correct)

    def predict_logprobs_for(self, contexts: np.ndarray) -> np.ndarray:
        """contexts: [N, order-1] int -> logprobs [N, 256]."""
        logp = self.log_probs()
        idx = tuple(contexts[:, i] for i in range(self.order - 1))
        return logp[idx]


class InterpolatedNgramModel:
    """lambda3*P3 + lambda2*P2 + lambda1*P1 (weights sum to 1, frozen)."""

    def __init__(self, weights: tuple[float, float, float] = (0.55, 0.35, 0.10),
                 alpha3: float = 0.05, alpha2: float = 0.1, alpha1: float = 1.0):
        w = np.asarray(weights, dtype=np.float64)
        w = w / w.sum()
        self.w1, self.w2, self.w3 = float(w[2]), float(w[1]), float(w[0])
        self.uni = UnigramModel(alpha1)
        self.bi = NgramModel(order=2, alpha=alpha2)
        self.tri = NgramModel(order=3, alpha=alpha3)

    def fit(self, data: bytes) -> "InterpolatedNgramModel":
        self.uni.fit(data)
        self.bi.fit(data)
        self.tri.fit(data)
        return self

    def evaluate_chunked(self, data: bytes, chunk: int = 100_000) -> dict:
        arr = np.frombuffer(data, dtype=np.uint8).astype(np.int64)
        logp1 = self.uni.log_probs()
        lp2 = self.bi.log_probs()
        lp3 = self.tri.log_probs()
        total_nll = 0.0
        correct = 0
        total = 0
        start = 0
        while start < len(arr) - 2:
            end = min(len(arr) - 2, start + chunk)
            ctx2, ctx1, nxt = (arr[start:end], arr[start + 1:end + 1],
                               arr[start + 2:end + 2])
            p = (self.w3 * np.exp(lp3[ctx2, ctx1]) + self.w2 * np.exp(lp2[ctx1])
                 + self.w1 * np.exp(logp1))
            chosen = p[np.arange(len(nxt)), nxt]
            pred = np.argmax(p, axis=1)
            total_nll += -float(np.log(np.maximum(chosen, 1e-300)).sum())
            correct += int((pred == nxt).sum())
            total += len(nxt)
            start = end
        return _metrics_from_nll(total_nll, total, correct)

    def evaluate(self, data: bytes) -> dict:
        arr = np.frombuffer(data, dtype=np.uint8).astype(np.int64)
        logp1 = self.uni.log_probs()
        lp2 = self.bi.log_probs()  # [256,256]
        lp3 = self.tri.log_probs()  # [256,256,256]
        ctx2, ctx1, nxt = arr[:-2], arr[1:-1], arr[2:]
        p = (self.w3 * np.exp(lp3[ctx2, ctx1]) + self.w2 * np.exp(lp2[ctx1])
             + self.w1 * np.exp(logp1))
        chosen = p[np.arange(len(nxt)), nxt]
        pred = np.argmax(p, axis=1)
        nll_sum = -float(np.log(np.maximum(chosen, 1e-300)).sum())
        return _metrics_from_nll(nll_sum, len(nxt), int((pred == nxt).sum()))
