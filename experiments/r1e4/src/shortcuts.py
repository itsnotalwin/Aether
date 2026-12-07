"""Deterministic shortcut baselines and order-sensitivity audits."""
from __future__ import annotations

from collections import Counter
import math

import torch

from reference import solve, validate_labels
from tasks import get_task, operation_slice


def _majority(y):
    counts = Counter(int(v) for v in y)
    return max(counts, key=lambda k: (counts[k], -k))


def _lookup(train_x, train_y, eval_x, key):
    groups = {}
    for row, target in zip(train_x, train_y):
        groups.setdefault(key(row), []).append(int(target))
    fallback = _majority(train_y)
    table = {k: _majority(v) for k, v in groups.items()}
    return torch.tensor([table.get(key(row), fallback) for row in eval_x], dtype=torch.int64)


def _bag_naive_bayes(train_x, train_y, eval_x, classes: int, vocab: int):
    token_counts = torch.ones((classes, vocab), dtype=torch.float64)
    class_counts = torch.ones(classes, dtype=torch.float64)
    for row, target in zip(train_x, train_y):
        c = int(target)
        class_counts[c] += 1
        token_counts[c] += torch.bincount(row, minlength=vocab).to(torch.float64)
    log_token = (token_counts / token_counts.sum(1, keepdim=True)).log()
    log_prior = (class_counts / class_counts.sum()).log()
    eval_counts = torch.stack([torch.bincount(row, minlength=vocab)
                               for row in eval_x]).to(torch.float64)
    scores = log_prior.repeat(eval_x.shape[0], 1) + eval_counts @ log_token.T
    return scores.argmax(1)


def class_balance(y, classes: int):
    counts = torch.bincount(y, minlength=classes)
    return {"counts": counts.tolist(),
            "frequencies": (counts / max(1, counts.sum())).tolist(),
            "max_frequency": float(counts.max() / max(1, counts.sum()))}


def shuffled_label_agreement(task_name: str, x, y, rng: torch.Generator, **kwargs):
    """Reference predictions after shuffling only executable operations.

    This is label agreement with the original targets, not neural accuracy. A high
    value exposes order-independence; graph prefixes/start tokens stay intact.
    """
    nodes = int(kwargs.get("n_nodes", 4))
    hits = 0
    for row, target in zip(x, y):
        shuffled = row.clone()
        sl = operation_slice(task_name, row, n_nodes=nodes)
        segment = shuffled[sl]
        shuffled[sl] = segment[torch.randperm(len(segment), generator=rng)]
        hits += int(solve(task_name, shuffled, **kwargs) == int(target))
    return hits / max(1, len(x))


def shortcut_audit(task_name: str, n: int = 2000, length: int = 8,
                   eval_length: int | None = None, seed: int = 91000, **kwargs):
    spec = get_task(task_name, **kwargs)
    train_rng = torch.Generator().manual_seed(seed)
    eval_rng = torch.Generator().manual_seed(seed + 1)
    shuffle_rng = torch.Generator().manual_seed(seed + 2)
    train_x, train_y = __import__("tasks").generate(
        task_name, n, length, train_rng, split="train", **kwargs)
    eval_x, eval_y = __import__("tasks").generate(
        task_name, n, eval_length or length, eval_rng, split="eval", **kwargs)
    reference = validate_labels(task_name, eval_x, eval_y, **kwargs)
    predictions = {
        "first_token": _lookup(train_x, train_y, eval_x, lambda r: int(r[0])),
        "last_token": _lookup(train_x, train_y, eval_x, lambda r: int(r[-1])),
        "length_only": _lookup(train_x, train_y, eval_x, lambda r: len(r)),
        "bag_naive_bayes": _bag_naive_bayes(train_x, train_y, eval_x,
                                            spec.num_classes, spec.vocab_size),
    }
    accuracies = {name: float((pred == eval_y).to(torch.float64).mean())
                  for name, pred in predictions.items()}
    majority = _majority(train_y)
    accuracies["majority"] = float((eval_y == majority).to(torch.float64).mean())
    shuffled = shuffled_label_agreement(task_name, eval_x, eval_y, shuffle_rng, **kwargs)
    # A near-perfect order-independent predictor invalidates a proposed primary task.
    rejected = any(accuracies[k] >= 0.95 for k in
                   ("bag_naive_bayes", "length_only", "first_token", "last_token"))
    best_order_independent = max(accuracies[k] for k in
                                 ("bag_naive_bayes", "length_only", "first_token", "last_token"))
    exact_solver_accuracy = 1.0 if reference["exact"] else 1.0 - reference["mismatches"] / max(1, n)
    within_2pp_of_exact = best_order_independent >= exact_solver_accuracy - 0.02
    return {
        "task": task_name, "task_version": spec.version, "examples_per_split": n,
        "length": length, "eval_length": eval_length or length,
        "options": {k: v for k, v in kwargs.items()},
        "reference": reference, "class_balance": class_balance(eval_y, spec.num_classes),
        "shortcut_accuracy": accuracies,
        "shuffled_reference_label_agreement": shuffled,
        "order_independent_solver_rejection": rejected,
        "majority_baseline_accuracy": accuracies["majority"],
        "best_order_independent_shortcut_accuracy": best_order_independent,
        "exact_solver_accuracy": exact_solver_accuracy,
        "rejection_rule": "reject if any order-independent shortcut >= 0.95 OR within 0.02 of exact_solver_accuracy",
        "order_sensitive": not (rejected or within_2pp_of_exact),
    }
