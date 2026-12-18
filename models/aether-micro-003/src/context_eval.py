"""Context-utilization evaluation for AETHER-M003, with M002 defects fixed.

1. Fixed-target context sweep: identical target positions scored with
   truncated contexts 9/16/32/64/128 so BPB differences isolate usable context.
2. Corrected natural-text repeat probe: for each target, the preceding 8-byte
   n-gram is searched ONLY inside the relevant preceding context window
   (t-128 .. t-16), never over the whole dataset (M002 searched globally, so a
   "repeat" could lie far outside the window). Candidates therefore have a
   genuine earlier copy inside the 128-byte context; the same targets are
   scored with 128-byte vs 9-byte context.
3. Earlier-context counterfactual sensitivity: the earlier occurrence of the
   repeated n-gram is perturbed and the change in the model's predictive
   distribution at the target measures dependence on that earlier information.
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
    model.eval()
    total_loss = total_acc = total_n = 0
    for start in range(0, len(positions), batch_size):
        chunk = positions[start:start + batch_size]
        x = torch.empty(len(chunk), context_len, dtype=torch.long)
        y = torch.empty(len(chunk), context_len, dtype=torch.long)
        for i, t in enumerate(chunk):
            s = t - context_len
            x[i] = torch.frombuffer(bytearray(data[s:t]), dtype=torch.uint8).long()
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


def context_sweep(model: torch.nn.Module, data: bytes, n_targets: int = 4096,
                  seed: int = 2024, limits: tuple[int, ...] = CONTEXT_LIMITS,
                  max_context: int = 128) -> dict:
    rng = np.random.default_rng(seed)
    lo = max_context
    hi = len(data) - 1
    if hi - lo < 1000:
        raise ValueError("evaluation data too short for context sweep")
    positions = sorted(rng.integers(lo, hi, size=min(n_targets, hi - lo)).tolist())
    out: dict = {"n_targets": len(positions), "limits": {}}
    for L in limits:
        out["limits"][str(L)] = _score_positions(model, data, positions, int(L))
    full = out["limits"][str(limits[-1])]["bits_per_byte"]
    for L in limits:
        out["limits"][str(L)]["gain_bits_vs_full"] = (
            out["limits"][str(L)]["bits_per_byte"] - full)
    return out


def find_repeat_targets(data: bytes, context_len: int = 128, ngram: int = 8,
                        n_targets: int = 1024, seed: int = 777,
                        min_gap: int = 8) -> dict:
    """Targets whose preceding ngram appears earlier ONLY within the window.

    Search range for an earlier occurrence start s: [t-context_len, t-ngram-min_gap].
    This is the M002 correction: the search is bounded by the relevant context
    window (and excludes overlapping occurrences), not the whole dataset.
    """
    if len(data) <= context_len + ngram:
        return {"positions": [], "distances": [], "n_candidates": 0}
    rng = np.random.default_rng(seed)
    positions: list[int] = []
    distances: list[int] = []
    for t in range(context_len, len(data) - 1):
        gram = data[t - ngram:t]
        lo = max(0, t - context_len)
        hi = t - ngram - min_gap  # inclusive search start
        if hi < lo:
            continue
        region = data[lo:hi + ngram]
        s = region.rfind(gram)
        if s < 0:
            continue
        abs_s = lo + s
        positions.append(t)
        distances.append(t - (abs_s + ngram))
    n_candidates = len(positions)
    if n_candidates > n_targets:
        pick = rng.choice(n_candidates, size=n_targets, replace=False)
        idx = sorted(int(i) for i in pick)
        positions = [positions[i] for i in idx]
        distances = [distances[i] for i in idx]
    return {"positions": positions, "distances": distances,
            "n_candidates": n_candidates, "context_len": context_len,
            "ngram": ngram, "search_rule":
            "earlier occurrence start in [t-context_len, t-ngram-min_gap]"}


def _distance_buckets(distances: list[int], exact: list[bool], correct: list[int],
                      total: list[int]) -> dict:
    bounds = [(0, 32), (32, 64), (64, 96), (96, 129)]
    out = {}
    for lo, hi in bounds:
        idx = [i for i, d in enumerate(distances) if lo <= d < hi]
        label = f"{lo}-{hi - 1}"
        n = len(idx)
        out[label] = {
            "n": n,
            "exact_rate": (sum(1 for i in idx if exact[i]) / n) if n else None,
            "byte_accuracy": ((sum(correct[i] for i in idx) /
                               max(1, sum(total[i] for i in idx))) if n else None),
        }
    return out


@torch.no_grad()
def repeat_probe(model: torch.nn.Module, data: bytes, n_targets: int = 1024,
                 seed: int = 777, context_len: int = 128) -> dict:
    found = find_repeat_targets(data, context_len=context_len,
                                n_targets=n_targets, seed=seed)
    positions = found["positions"]
    if not positions:
        return {"n_targets": 0, "note": "no in-window repeats found"}
    full = _score_positions(model, data, positions, context_len)
    short = _score_positions(model, data, positions, min(9, context_len))
    return {
        "n_targets": len(positions),
        "n_candidates": found["n_candidates"],
        "mean_distance": float(np.mean(found["distances"])),
        "min_distance": int(min(found["distances"])),
        "max_distance": int(max(found["distances"])),
        "search_rule": found["search_rule"],
        "full_128": full,
        "short_9": short,
        "gain_bits": short["bits_per_byte"] - full["bits_per_byte"],
        "note": ("positive gain means earlier in-window context helps on repeated "
                 "n-grams; search is bounded to the preceding window (M002 fix)"),
    }


@torch.no_grad()
def earlier_context_counterfactual(model: torch.nn.Module, data: bytes,
                                   n_targets: int = 256, seed: int = 778,
                                   context_len: int = 128) -> dict:
    """Perturb the earlier copy of a repeated n-gram; measure prediction change."""
    found = find_repeat_targets(data, context_len=context_len,
                                n_targets=n_targets, seed=seed)
    positions, distances = found["positions"], found["distances"]
    if not positions:
        return {"n_targets": 0}
    model.eval()
    tv: list[float] = []
    kl: list[float] = []
    dlogp: list[float] = []
    changed_byte: list[int] = []
    for t in positions:
        gram = data[t - 8:t]
        lo = max(0, t - context_len)
        hi = t - 8 - 8
        region = data[lo:hi + 8]
        s = lo + region.rfind(gram)
        cf = bytearray(data)
        pos = s + 4
        cf[pos] = (cf[pos] + 1) % 256
        x1 = torch.tensor(list(data[t - context_len:t]), dtype=torch.long).unsqueeze(0)
        x2 = torch.tensor(list(cf[t - context_len:t]), dtype=torch.long).unsqueeze(0)
        p1 = F.softmax(model(x1)[0, -1], dim=-1)
        p2 = F.softmax(model(x2)[0, -1], dim=-1)
        tv.append(float(0.5 * (p1 - p2).abs().sum().item()))
        kl.append(float((p1 * (p1.clamp_min(1e-12).log() -
                               p2.clamp_min(1e-12).log())).sum().item()))
        tgt = int(data[t])
        dlogp.append(float((p1[tgt].clamp_min(1e-12).log() -
                            p2[tgt].clamp_min(1e-12).log()).item()))
        changed_byte.append(int(cf[pos] != data[pos]))
    return {
        "n_targets": len(positions),
        "mean_distance": float(np.mean(distances)),
        "mean_total_variation": float(np.mean(tv)),
        "mean_kl_divergence": float(np.mean(kl)),
        "mean_abs_delta_true_logprob": float(np.mean(np.abs(dlogp))),
        "fraction_targets_tv_gt_0.01": float(np.mean([x > 0.01 for x in tv])),
        "mean_byte_change_rate": float(np.mean(changed_byte)),
        "note": ("larger values mean the prediction depends more on the earlier "
                 "in-window occurrence (earlier-context counterfactual)"),
    }
