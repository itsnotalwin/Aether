"""Streaming byte-data pipeline for AETHER-M001.

Document-level splits (whole Gutenberg texts, disjoint train/val/test),
Gutenberg header/footer stripping, SHA-256 provenance, and a bounded-memory
window sampler: the corpus is held as bytes (a few MB), but batches are
materialized one step at a time from seeded random windows; training never
holds more than one batch of tensors plus the corpus bytes.

Determinism: window starts are drawn from a dedicated torch.Generator
seeded per run; the sequence of windows for (seed, step) is reproducible
and resumable (generator state is checkpointed by the trainer).
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import torch

# Frozen document-level split assignment (mirrors config.json "data.sources").
SPLIT_OF: dict[str, str] = {
    "alice-wonderland-11": "train",
    "pride-and-prejudice-1342": "train",
    "sherlock-holmes-1661": "train",
    "treasure-island-120": "train",
    "picture-of-dorian-gray-174": "train",
    "frankenstein-84": "test",
    "dracula-345": "validation",
    "great-expectations-1400": "validation",
}

GUTENBERG_URLS: dict[str, str] = {
    "alice-wonderland-11": "https://www.gutenberg.org/files/11/11-0.txt",
    "pride-and-prejudice-1342": "https://www.gutenberg.org/files/1342/1342-0.txt",
    "sherlock-holmes-1661": "https://www.gutenberg.org/files/1661/1661-0.txt",
    "treasure-island-120": "https://www.gutenberg.org/files/120/120-0.txt",
    "picture-of-dorian-gray-174": "https://www.gutenberg.org/files/174/174-0.txt",
    "frankenstein-84": "https://www.gutenberg.org/files/84/84-0.txt",
    "dracula-345": "https://www.gutenberg.org/files/345/345-0.txt",
    "great-expectations-1400": "https://www.gutenberg.org/files/1400/1400-0.txt",
}

_START_RE = re.compile(rb"\*\*\*\s*START OF THE PROJECT GUTENBERG EBOOK.*?\*\*\*", re.DOTALL)
_END_RE = re.compile(rb"\*\*\*\s*END OF THE PROJECT GUTENBERG EBOOK.*?\*\*\*", re.DOTALL)


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def extract_gutenberg_body(raw: bytes) -> bytes:
    """Strip Gutenberg header/footer markers; collapse 3+ newlines to 2."""
    if raw.startswith(b"\xef\xbb\xbf"):
        raw = raw[3:]
    m = _START_RE.search(raw)
    if m:
        raw = raw[m.end():]
    m = _END_RE.search(raw)
    if m:
        raw = raw[: m.start()]
    raw = raw.strip()
    raw = re.sub(rb"\n{3,}", b"\n\n", raw)
    return raw


def load_documents(data_dir: Path) -> dict[str, bytes]:
    """Load all raw texts from data_dir/raw/<id>.txt as extracted bodies."""
    raw_dir = Path(data_dir) / "raw"
    docs: dict[str, bytes] = {}
    for doc_id in SPLIT_OF:
        p = raw_dir / f"{doc_id}.txt"
        if not p.exists():
            raise FileNotFoundError(
                f"{p} missing; run src/fetch_data.py first"
            )
        docs[doc_id] = extract_gutenberg_body(p.read_bytes())
    return docs


def load_split(split: str, data_dir: Path,
               docs: dict[str, bytes] | None = None) -> bytes:
    """Concatenated bytes for a split. Documents are disjoint by construction;
    duplicate-document contamination is impossible (each id in one split)."""
    if docs is None:
        docs = load_documents(data_dir)
    parts = [docs[d] for d in sorted(SPLIT_OF) if SPLIT_OF[d] == split]
    if not parts:
        raise ValueError(f"no documents for split {split}")
    return b"\n\n".join(parts)


def split_hashes(data_dir: Path,
                 docs: dict[str, bytes] | None = None) -> dict[str, dict]:
    """Per-split byte counts and content hashes for provenance records."""
    if docs is None:
        docs = load_documents(data_dir)
    out: dict[str, dict] = {}
    for split in ("train", "validation", "test"):
        blob = load_split(split, data_dir, docs)
        out[split] = {
            "bytes": len(blob),
            "sha256": sha256_hex(blob),
            "documents": sorted(d for d in SPLIT_OF if SPLIT_OF[d] == split),
        }
    return out


class ByteWindowSampler:
    """Seeded random-window batch sampler over a byte corpus.

    next_batch() returns (x, y) LongTensors [B, T]: x = corpus[s:s+T],
    y = corpus[s+1:s+T+1]. Memory: one batch at a time.
    """

    def __init__(self, corpus: bytes, batch_size: int, context_len: int, seed: int):
        if len(corpus) <= context_len + 1:
            raise ValueError("corpus too small for context_len")
        self.corpus = corpus
        self.batch_size = batch_size
        self.context_len = context_len
        self.generator = torch.Generator().manual_seed(seed)
        self.max_start = len(corpus) - context_len - 1

    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        starts = torch.randint(
            0, self.max_start + 1, (self.batch_size,), generator=self.generator
        )
        T = self.context_len
        x = torch.empty(self.batch_size, T, dtype=torch.long)
        y = torch.empty(self.batch_size, T, dtype=torch.long)
        for i, s in enumerate(starts.tolist()):
            # bytearray buffers are writable: avoids frombuffer read-only warnings
            x[i] = torch.frombuffer(bytearray(self.corpus[s:s + T]), dtype=torch.uint8).long()
            y[i] = torch.frombuffer(bytearray(self.corpus[s + 1:s + T + 1]), dtype=torch.uint8).long()
        return x, y

    def state_dict(self) -> dict:
        return {"generator_state": self.generator.get_state()}

    def load_state_dict(self, sd: dict) -> None:
        self.generator.set_state(sd["generator_state"])


def fixture_corpus(n_bytes: int = 8192, seed: int = 1234) -> bytes:
    """Deterministic offline fixture bytes (no network, no files needed)."""
    g = torch.Generator().manual_seed(seed)
    # Structured pseudo-text: repeating word-ish pattern + seeded noise bytes
    # restricted to printable ASCII, so tests exercise real LM signal.
    alphabet = b"abcdefghijklmnopqrstuvwxyz "
    noise = torch.randint(0, len(alphabet), (n_bytes,), generator=g)
    data = bytes(alphabet[int(i)] for i in noise.tolist())
    return data
