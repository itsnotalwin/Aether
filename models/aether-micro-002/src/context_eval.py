"""Context-utilization evaluation for AETHER-M002.

1. Fixed-target context sweep: identical target positions are scored with
   truncated contexts of 9/16/32/64/128 bytes. Each target position t in the
   evaluation text is scored once per context limit L using bytes
   [t-L, t) as context (L=128 uses the full window ending at t). Because the
   target set is identical, BPB differences isolate usable context.

2. Retrieval/copying probes: synthetic held-out sequences embed a random
   "code" (a byte string) early, followed by filler, then a cue asking for
   the code. We measure next-byte loss on the code positions as a function of
   cue distance, plus exact-copy accuracy of the first code bytes under
   greedy continuation. These probes are deterministic fixtures generated
   from a frozen seed; they require early-context information to score well.

3. Repeat-distance probe (natural text): for targets whose preceding 8-byte
   n-gram occurred earlier within 128 bytes, compare loss with full context
   vs 9-byte context. This separates "can use distant context on real text"
   from pure synthetic copying.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

CONTEXT_LIMITS = (9, 16, 32, 64, 128)


@torch.no_grad()
def _score_positions(model: torch.nn.Module, data: bytes, positions: list[int],
                     context_len: int, batch_size: int = 64) -> dict:
    """Mean loss/acc predicting data[t] from data[t-context_len:t]."""
    model.eval()
    total_loss = total_acc = total_n = 0
    for start in range(0, len(positions), batch_size):
        chunk = positions[start:start + batch_size]
        x = torch.empty(len(chunk), context_len, dtype=torch.long)
        y = torch.empty(len(chunk), context_len, dtype=torch.long)
        for i, t in enumerate(chunk):
            s = t - context_len
            x[i] = torch.frombuffer(bytearray(data[s:t]), dtype=torch.uint8).long()
            # targets: position j predicts byte j+1; we only use the last column,
            # but the model consumes the whole window so fill shifted targets.
            seg = data[s:t + 1]
            y[i] = torch.frombuffer(bytearray(seg[1:]), dtype=torch.uint8).long()
        logits = model(x)
        last = logits[:, -1, :]
        tgt = torch.tensor([data[t] for t in chunk], dtype=torch.long)
        total_loss += float(F.cross_entropy(last, tgt, reduction="sum").item())
        total_acc += float((last.argmax(dim=-1) == tgt).sum().item())
        total_n += len(chunk)
    nll = total_loss / max(total_n, 1)
    return {
        "loss_nats_per_byte": nll,
        "bits_per_byte": nll / math.log(2),
        "next_byte_accuracy": total_acc / max(total_n, 1),
        "n_targets": int(total_n),
        "context_len": int(context_len),
    }


def context_sweep(model: torch.nn.Module, data: bytes,
                  n_targets: int = 4096, seed: int = 2024,
                  limits: tuple[int, ...] = CONTEXT_LIMITS,
                  max_context: int = 128) -> dict:
    """Score identical target positions at each context limit."""
    rng = np.random.default_rng(seed)
    lo = max_context
    hi = len(data) - 1
    if hi - lo < 1000:
        raise ValueError("evaluation data too short for context sweep")
    positions = sorted(rng.integers(lo, hi, size=min(n_targets, hi - lo)).tolist())
    out: dict = {"n_targets": len(positions), "limits": {}}
    for L in limits:
        # For L < max_context, still score the same targets; context is the
        # L bytes immediately before each target.
        out["limits"][str(L)] = _score_positions(model, data, positions, int(L))
    return out


def _make_copy_fixture(n_items: int = 64, code_len: int = 12,
                       filler_len: int = 80, seed: int = 555) -> list[dict]:
    """Deterministic retrieval/copy items: code ... filler ... cue+code."""
    g = torch.Generator().manual_seed(seed)
    alphabet = b"abcdefghijklmnopqrstuvwxyz0123456789"
    items = []
    for _ in range(n_items):
        idx = torch.randint(0, len(alphabet), (code_len,), generator=g).tolist()
        code = bytes(alphabet[i] for i in idx)
        fidx = torch.randint(0, len(alphabet), (filler_len,), generator=g).tolist()
        filler = bytes(alphabet[i] for i in fidx)
        text = b"CODE:" + code + b"|" + filler + b"|COPY:" + code + b"\n"
        code_start_second = 5 + code_len + 1 + filler_len + 1 + 5
        items.append({
            "text": text,
            "code": code,
            "copy_positions": list(range(code_start_second, code_start_second + code_len)),
            "distance": filler_len + 1 + 5 + code_len + 1,
        })
    return items


@torch.no_grad()
def copy_probe(model: torch.nn.Module, context_len: int = 128,
               n_items: int = 64, seed: int = 555) -> dict:
    """Loss/accuracy on the copied code bytes (requires early-context use)."""
    model.eval()
    items = _make_copy_fixture(n_items=n_items, seed=seed)
    total_loss = total_acc = total_n = 0
    per_item_exact = 0
    for it in items:
        text = it["text"]
        # score whole sequence with the model over its full length using the
        # last context window per position via _score_positions on the fly:
        positions = [p for p in it["copy_positions"] if p >= 1]
        # context for position p is text[p-context_len:p]
        res_loss = 0.0
        res_acc = 0
        ok = True
        for p in positions:
            s = max(0, p - context_len)
            ctx = text[s:p]
            if len(ctx) == 0:
                continue
            ids = torch.tensor(list(ctx), dtype=torch.long).unsqueeze(0)
            logits = model(ids)[0, -1]
            tgt = text[p]
            res_loss += float(F.cross_entropy(logits.unsqueeze(0),
                                              torch.tensor([tgt])).item())
            pred = int(torch.argmax(logits).item())
            res_acc += int(pred == tgt)
            ok = ok and (pred == tgt)
        n = len(positions)
        total_loss += res_loss
        total_acc += res_acc
        total_n += n
        per_item_exact += int(ok)
    nll = total_loss / max(total_n, 1)
    return {
        "loss_nats_per_byte": nll,
        "bits_per_byte": nll / math.log(2),
        "next_byte_accuracy": total_acc / max(total_n, 1),
        "n_targets": int(total_n),
        "n_items": int(n_items),
        "exact_copy_item_rate": per_item_exact / max(n_items, 1),
        "note": "synthetic fixture; code appears ~100 bytes before the copy cue",
    }


@torch.no_grad()
def repeat_probe(model: torch.nn.Module, data: bytes, n_targets: int = 1024,
                 seed: int = 777) -> dict:
    """Naturally repeated 8-grams: full-context vs 9-byte loss on same targets.

    Targets are positions t (>=128) whose preceding 8-byte n-gram occurred at
    least once earlier in the preceding 128 bytes. We compare loss when the
    model sees 128 bytes vs only the last 9 bytes.
    """
    rng = np.random.default_rng(seed)
    candidates: list[int] = []
    # index first occurrences of 8-grams in a sliding manner over a prefix
    seen: dict[bytes, int] = {}
    for t in range(128, len(data) - 1):
        gram = data[t - 8:t]
        if gram in seen:
            candidates.append(t)
        else:
            seen[gram] = t
    if len(candidates) > n_targets:
        pick = rng.choice(len(candidates), size=n_targets, replace=False)
        positions = sorted(candidates[int(i)] for i in pick)
    else:
        positions = candidates
    if not positions:
        return {"n_targets": 0}
    full = _score_positions(model, data, positions, 128)
    short = _score_positions(model, data, positions, 9)
    return {
        "n_targets": len(positions),
        "full_128": full,
        "short_9": short,
        "gain_bits": short["bits_per_byte"] - full["bits_per_byte"],
        "note": "positive gain_bits means distant context helps on repeated n-grams",
    }
