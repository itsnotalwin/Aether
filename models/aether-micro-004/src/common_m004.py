"""AETHER-M004 common helpers: paths, corpus loading, model build, eval primitives.

Shared by training, benchmark, evaluation, and packaging scripts. Pure
inference/training utility code: no network access, no download in training
paths (all natural text comes from the frozen local caches recorded in
data/manifest.json).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
M004_DIR = HERE.parent
SRC_DIR = HERE
sys.path.insert(0, str(SRC_DIR))

import models as M  # noqa: E402
import stream_data_m004 as sd  # noqa: E402

CONFIG_PATH = M004_DIR / "config.json"
MANIFEST_PATH = M004_DIR / "data" / "manifest.json"
RAW_DIR = M004_DIR / "data" / "raw"
RESULTS_DIR = M004_DIR / "results"

EOA_BYTE = 0
CONTEXT_LEN = 128
BATCH_SIZE = 32
RATIO = 0.15
ANSWER_WEIGHT = 20.0

CONDITIONS = ("A", "B", "C")
COND_IDX = {"A": 0, "B": 1, "C": 2}
TOTAL_STEPS = 4882
BYTES_PER_STEP = 4096
MILESTONE_STEPS = {244: 1_000_000, 1220: 5_000_000, 2441: 10_000_000, 4882: 20_000_000}


def load_config() -> dict:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def load_manifest() -> dict:
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def split_doc_ids(split: str) -> list[str]:
    m = load_manifest()
    return sorted(d["doc_id"] for d in m["documents"] if d["split"] == split)


def split_gutenberg_ids(split: str) -> list[str]:
    m = load_manifest()
    return sorted(d["doc_id"] for d in m["documents"]
                  if d["split"] == split and d["source"] != "simple_wikipedia")


def split_wiki_ids(split: str) -> list[str]:
    m = load_manifest()
    return sorted(d["doc_id"] for d in m["documents"]
                  if d["split"] == split and d["source"] == "simple_wikipedia")


def manifest_record(doc_id: str) -> dict:
    m = load_manifest()
    for d in m["documents"]:
        if d["doc_id"] == doc_id:
            return d
    raise KeyError(doc_id)


def body_bytes(doc_id: str) -> bytes:
    """Normalized body for one cached document (Gutenberg markers stripped;
    wiki files store plaintext extracts verbatim)."""
    path = sd.resolve_document_path(doc_id, RAW_DIR)
    raw = path.read_bytes()
    if doc_id.startswith("wiki_"):
        body = raw.strip()
    else:
        body = sd.extract_gutenberg_body(raw)
    return body


def split_corpus_bytes(split: str) -> bytes:
    """Concatenated eval corpus for a split (bounded: validation/test only)."""
    parts = []
    for doc_id in split_doc_ids(split):
        parts.append(body_bytes(doc_id))
    data = b"\n\n".join(parts)
    if b"\x00" in data:
        raise RuntimeError(f"split {split} corpus contains byte 0x00 (EOA collision)")
    return data


def build_hybrid() -> torch.nn.Module:
    cfg = dict(M.ARCH_CONFIGS["hybrid"])
    return M.build_model("hybrid", cfg)


def count_params(model: torch.nn.Module) -> int:
    return M.count_parameters(model)


def model_config_dict() -> dict:
    cfg = dict(M.ARCH_CONFIGS["hybrid"])
    cfg["conv_dilations"] = list(cfg["conv_dilations"])
    return cfg


def natural_seed(parent_seed: int, condition: str) -> int:
    return 910000 + int(parent_seed) * 1000 + COND_IDX[condition] * 10


def mixture_seed(parent_seed: int, condition: str) -> int:
    return natural_seed(parent_seed, condition) + 100


def procedural_seed(parent_seed: int, condition: str) -> int:
    if condition == "B":
        return 920000 + int(parent_seed) * 100 + 7919
    if condition == "C":
        return 930000 + int(parent_seed) * 100
    raise ValueError(f"condition {condition} has no procedural stream")


def parent_weights_path(parent_seed: int) -> Path:
    return (M004_DIR.parent / "aether-micro-003" / "results" / "runs"
            / f"main_hybrid_mixed_seed{parent_seed}" / "milestone_9998336.weights.pt")


def parent_training_path(parent_seed: int) -> Path:
    return (M004_DIR.parent / "aether-micro-003" / "results" / "runs"
            / f"main_hybrid_mixed_seed{parent_seed}" / "milestone_9998336.pt")


def sha256_file(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def lr_at_step(step: int, total_steps: int, base_lr: float = 0.0015,
               warmup_fraction: float = 0.05, min_lr_fraction: float = 0.1) -> float:
    """Cosine schedule with linear warmup (step is 0-based completed steps)."""
    import math
    total = max(1, total_steps)
    warm = max(1, int(round(warmup_fraction * total)))
    if step < warm:
        return base_lr * (step + 1) / warm
    t = (step - warm) / max(1, total - warm)
    t = min(1.0, max(0.0, t))
    floor = base_lr * min_lr_fraction
    return floor + 0.5 * (base_lr - floor) * (1.0 + math.cos(math.pi * t))


@torch.no_grad()
def eval_bpb(model: torch.nn.Module, data: bytes, batch_size: int = 32,
             max_windows: int | None = None, seed: int = 0) -> dict:
    """Bits-per-byte + next-byte accuracy over strided 128-byte windows."""
    model.eval()
    ctx = CONTEXT_LEN
    need = ctx + 1
    if len(data) < need:
        raise ValueError("eval data too short")
    starts = list(range(0, len(data) - ctx, ctx // 2))
    if max_windows is not None and len(starts) > max_windows:
        g = torch.Generator().manual_seed(int(seed))
        perm = torch.randperm(len(starts), generator=g)[:max_windows].tolist()
        starts = [starts[i] for i in sorted(perm)]
    tot_nll = 0.0
    tot_acc = 0
    tot_n = 0
    for s in range(0, len(starts), batch_size):
        chunk = starts[s:s + batch_size]
        x = torch.empty(len(chunk), ctx, dtype=torch.long)
        y = torch.empty(len(chunk), ctx, dtype=torch.long)
        for i, st in enumerate(chunk):
            seg = data[st:st + need]
            x[i] = torch.frombuffer(bytearray(seg[:ctx]), dtype=torch.uint8).long()
            y[i] = torch.frombuffer(bytearray(seg[1:need]), dtype=torch.uint8).long()
        logits = model(x)
        nll = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum")
        tot_nll += float(nll.item())
        tot_acc += int((logits.argmax(dim=-1) == y).sum().item())
        tot_n += int(y.numel())
    import math as _math
    return {
        "bits_per_byte": (tot_nll / tot_n) / _math.log(2) if tot_n else float("inf"),
        "loss_nats_per_byte": tot_nll / tot_n if tot_n else float("inf"),
        "next_byte_accuracy": tot_acc / tot_n if tot_n else 0.0,
        "n_target_bytes": int(tot_n),
        "n_windows": int(len(starts)),
    }


@torch.no_grad()
def generate_greedy(model: torch.nn.Module, prompt: bytes, n_bytes: int,
                    context_len: int = CONTEXT_LEN) -> bytes:
    """Greedy continuation of exactly n_bytes bytes (no sampling, no EOA stop)."""
    model.eval()
    window = bytearray(prompt[-context_len:])
    out = bytearray()
    for _ in range(int(n_bytes)):
        x = torch.tensor([list(window[-context_len:])], dtype=torch.long)
        # pad left with spaces if the prompt is shorter than the context
        if x.size(1) < context_len:
            pad = torch.full((1, context_len - x.size(1)), 32, dtype=torch.long)
            x = torch.cat([pad, x], dim=1)
        nxt = int(model(x)[0, -1].argmax().item())
        out.append(nxt)
        window.append(nxt)
    return bytes(out)


@torch.no_grad()
def generate_free(model: torch.nn.Module, prompt: bytes,
                  max_bytes: int = 32, context_len: int = CONTEXT_LEN,
                  eoa_byte: int = EOA_BYTE) -> tuple[bytes, bool]:
    """Greedy generation until EOA byte or the safety cap.

    Returns (answer_bytes_without_eoa, terminated_with_eoa)."""
    model.eval()
    window = bytearray(prompt[-context_len:])
    out = bytearray()
    terminated = False
    for _ in range(int(max_bytes)):
        x = torch.tensor([list(window[-context_len:])], dtype=torch.long)
        if x.size(1) < context_len:
            pad = torch.full((1, context_len - x.size(1)), 32, dtype=torch.long)
            x = torch.cat([pad, x], dim=1)
        nxt = int(model(x)[0, -1].argmax().item())
        if nxt == int(eoa_byte):
            terminated = True
            break
        out.append(nxt)
        window.append(nxt)
    return bytes(out), terminated


def timed(fn, *args, **kwargs):
    t0 = time.perf_counter()
    out = fn(*args, **kwargs)
    return out, time.perf_counter() - t0
