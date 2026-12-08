"""Autoregressive retrieval evaluation for AETHER-M003 (M002 defect fix).

M002 reported a teacher-forced per-position "exact copy" rate: every answer
position was scored while the model was fed the true preceding answer bytes.
That is not generation. M003's primary metric is genuine autoregressive
accuracy: the prompt is fed once, then every answer byte is generated from the
model's own previous outputs. Teacher-forced next-byte loss/accuracy is kept
strictly as a separate diagnostic.

Splits come from procedural.generate_eval_items:
  eval_in_distribution  training formats, unseen seeds/values/distractors
  eval_heldout_template held-out formatting templates + OOD distractors
  counterfactual        paired prompts differing only in the stored value
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

import procedural

DISTANCE_BUCKETS = ((0, 32), (32, 64), (64, 96), (96, 128))


@torch.no_grad()
def generate_answer(model: torch.nn.Module, prompt: bytes, n_bytes: int,
                    context_len: int = 128) -> bytes:
    """Greedy autoregressive generation; no true answer bytes are ever fed."""
    model.eval()
    seq = bytearray(prompt)
    start = len(seq)
    for _ in range(int(n_bytes)):
        window = bytes(seq[-context_len:])
        ids = torch.tensor(list(window), dtype=torch.long).unsqueeze(0)
        nxt = int(model(ids)[0, -1].argmax().item())
        seq.append(nxt)
    return bytes(seq[start:])


@torch.no_grad()
def teacher_forced_metrics(model: torch.nn.Module, full: bytes, answer_start: int,
                           answer_len: int, context_len: int = 128) -> dict:
    """Diagnostic only: score answer bytes with the true prefix/answer fed in."""
    model.eval()
    loss = 0.0
    correct = 0
    for i in range(answer_len):
        end = answer_start + i
        s = max(0, end - context_len)
        ctx = full[s:end]
        ids = torch.tensor(list(ctx), dtype=torch.long).unsqueeze(0)
        logits = model(ids)[0, -1]
        tgt = int(full[end])
        loss += float(F.cross_entropy(logits.unsqueeze(0),
                                      torch.tensor([tgt])).item())
        correct += int(int(logits.argmax().item()) == tgt)
    n = max(1, answer_len)
    return {"bits_per_byte": loss / n / math.log(2),
            "per_byte_accuracy": correct / n,
            "exact_item": bool(correct == answer_len),
            "n_answer_bytes": int(answer_len)}


def _bucket_label(distance: int) -> str:
    for lo, hi in DISTANCE_BUCKETS:
        if lo <= distance < hi:
            return f"{lo}-{hi - 1}"
    return "other"


def _empty_bucket() -> dict:
    return {"n_items": 0, "n_answer_bytes": 0, "correct_answer_bytes": 0,
            "exact_items": 0}


def _add(bucket: dict, exact: bool, correct: int, n: int) -> None:
    bucket["n_items"] += 1
    bucket["exact_items"] += int(exact)
    bucket["correct_answer_bytes"] += int(correct)
    bucket["n_answer_bytes"] += int(n)


def _finalize(bucket: dict) -> dict:
    out = dict(bucket)
    out["exact_item_rate"] = (bucket["exact_items"] / bucket["n_items"]
                              if bucket["n_items"] else None)
    out["per_byte_accuracy"] = (bucket["correct_answer_bytes"] /
                                bucket["n_answer_bytes"]
                                if bucket["n_answer_bytes"] else None)
    return out


def _sample(item: dict, generated: bytes) -> dict:
    return {
        "template": item["template"],
        "task": item.get("task", "kv"),
        "n_pairs": item["n_pairs"],
        "distance": item["distance"],
        "prompt_text": item["prompt"].decode("latin-1"),
        "expected_text": item["answer"].decode("latin-1"),
        "generated_text": generated.decode("latin-1"),
        "exact": generated == item["answer"],
    }


def evaluate_items(model: torch.nn.Module, items: list[dict],
                   context_len: int = 128, keep_samples: int = 8) -> dict:
    totals = _empty_bucket()
    by_distance: dict[str, dict] = {}
    by_template: dict[str, dict] = {}
    by_task: dict[str, dict] = {}
    tf_bits = 0.0
    tf_correct = 0
    tf_exact = 0
    tf_n = 0
    samples: list[dict] = []
    counter = {"n_pairs": 0, "answer_changed": 0, "both_exact": 0,
               "changed_and_each_correct": 0, "base_exact": 0, "alt_exact": 0,
               "base_correct_bytes": 0, "alt_correct_bytes": 0,
               "n_answer_bytes": 0}
    for item in items:
        gen = generate_answer(model, item["prompt"], len(item["answer"]), context_len)
        correct = sum(1 for a, b in zip(gen, item["answer"]) if a == b)
        exact = (gen == item["answer"])
        _add(totals, exact, correct, len(item["answer"]))
        _add(by_distance.setdefault(_bucket_label(int(item["distance"])),
                                    _empty_bucket()), exact, correct,
             len(item["answer"]))
        _add(by_template.setdefault(item["template"], _empty_bucket()), exact,
             correct, len(item["answer"]))
        _add(by_task.setdefault(item.get("task", "kv"), _empty_bucket()), exact,
             correct, len(item["answer"]))
        tf = teacher_forced_metrics(model, item["full_bytes"],
                                    item["answer_start"], len(item["answer"]),
                                    context_len)
        tf_bits += tf["bits_per_byte"] * tf["n_answer_bytes"]
        tf_correct += round(tf["per_byte_accuracy"] * tf["n_answer_bytes"])
        tf_exact += int(tf["exact_item"])
        tf_n += tf["n_answer_bytes"]
        if len(samples) < keep_samples:
            samples.append(_sample(item, gen))
        if "counterfactual" in item:
            cf = item["counterfactual"]
            gen_alt = generate_answer(model, cf["prompt"], len(cf["answer"]),
                                      context_len)
            base_correct = sum(1 for a, b in zip(gen, item["answer"]) if a == b)
            alt_correct = sum(1 for a, b in zip(gen_alt, cf["answer"]) if a == b)
            counter["n_pairs"] += 1
            counter["answer_changed"] += int(gen != gen_alt)
            counter["base_exact"] += int(gen == item["answer"])
            counter["alt_exact"] += int(gen_alt == cf["answer"])
            counter["both_exact"] += int(gen == item["answer"] and
                                         gen_alt == cf["answer"])
            counter["changed_and_each_correct"] += int(
                gen != gen_alt and gen == item["answer"] and gen_alt == cf["answer"])
            counter["base_correct_bytes"] += base_correct
            counter["alt_correct_bytes"] += alt_correct
            counter["n_answer_bytes"] += len(item["answer"]) + len(cf["answer"])
    result = {
        "n_items": len(items),
        "autoregressive": _finalize(totals),
        "teacher_forced_diagnostic": {
            "n_items": len(items),
            "n_answer_bytes": int(tf_n),
            "bits_per_byte": (tf_bits / tf_n) if tf_n else None,
            "per_byte_accuracy": (tf_correct / tf_n) if tf_n else None,
            "exact_item_rate": (tf_exact / len(items)) if items else None,
        },
        "by_distance": {k: _finalize(v) for k, v in sorted(by_distance.items())},
        "by_template": {k: _finalize(v) for k, v in sorted(by_template.items())},
        "by_task": {k: _finalize(v) for k, v in sorted(by_task.items())},
        "samples": samples,
        "note": ("primary = autoregressive generation with model-produced prefix; "
                 "teacher_forced_* is a diagnostic only and is not copy accuracy"),
    }
    if counter["n_pairs"]:
        n = counter["n_pairs"]
        result["counterfactual"] = {
            "n_pairs": n,
            "answer_change_rate": counter["answer_changed"] / n,
            "both_exact_rate": counter["both_exact"] / n,
            "changed_and_each_correct_rate": counter["changed_and_each_correct"] / n,
            "base_exact_rate": counter["base_exact"] / n,
            "alt_exact_rate": counter["alt_exact"] / n,
            "per_byte_accuracy": (
                (counter["base_correct_bytes"] + counter["alt_correct_bytes"]) /
                max(1, counter["n_answer_bytes"])),
        }
    return result


def evaluate_retrieval(model: torch.nn.Module, cfg: dict,
                       context_len: int = 128) -> dict:
    proc_cfg = cfg.get("procedural_data", {}).get("generator_config") or \
        procedural.default_config()
    spec = cfg.get("retrieval_eval", {})
    n_id = int(spec.get("in_distribution_items", 256))
    n_ood = int(spec.get("ood_items", 256))
    n_cf = int(spec.get("counterfactual_pairs", 256))
    seeds = spec.get("eval_seeds", {})
    out = {}
    out["eval_in_distribution"] = evaluate_items(
        model, procedural.generate_eval_items(
            n_id, "eval_in_distribution",
            int(seeds.get("in_distribution", 7000001)), config=proc_cfg),
        context_len=context_len)
    out["eval_heldout_template"] = evaluate_items(
        model, procedural.generate_eval_items(
            n_ood, "eval_heldout_template",
            int(seeds.get("heldout_template", 7000002)), config=proc_cfg),
        context_len=context_len)
    out["counterfactual"] = evaluate_items(
        model, procedural.generate_eval_items(
            n_cf, "counterfactual",
            int(seeds.get("counterfactual", 7000003)), config=proc_cfg),
        context_len=context_len, keep_samples=4)
    return out
