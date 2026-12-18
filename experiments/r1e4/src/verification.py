"""Deterministic baseline accuracies on paired evaluation data (Stage C v2).

Baselines are computed by NATIVE generators (never the pipeline RNG or models):
for each (task, seed, length), train data at length 8 (seed+70000 train
generator, n=1024) fits majority / first-token / last-token / bag log-odds
predictors, scored on the SAME eval data the models see (seed+90000+length*1000,
split='eval', n=1024). Numbers depend only on (task, seed, length), so every
architecture record carries identical values -- that is the point of pairing.
"""
from __future__ import annotations

import torch

from shortcuts import _bag_naive_bayes, _lookup, _majority
from tasks import generate, get_task


def eval_seed(seed, length):
    """Paired evaluation data seed for (seed, length); train.py must match."""
    return int(seed) + 90000 + int(length) * 1000


def baseline_accuracies(task_name, seed, lengths, n=1024):
    """Majority + order-independent shortcut accuracies per eval length."""
    spec = get_task(task_name)
    train_gen = torch.Generator().manual_seed(int(seed) + 70000)
    train_x, train_y = generate(task_name, n, 8, train_gen, split="train")
    majority_label = _majority(train_y)
    out = {}
    for length in lengths:
        gen = torch.Generator().manual_seed(eval_seed(seed, length))
        eval_x, eval_y = generate(task_name, n, int(length), gen, split="eval")
        first = _lookup(train_x, train_y, eval_x, lambda r: int(r[0]))
        last = _lookup(train_x, train_y, eval_x, lambda r: int(r[-1]))
        bag = _bag_naive_bayes(train_x, train_y, eval_x, spec.num_classes, spec.vocab_size)
        maj = torch.full_like(eval_y, majority_label)
        accs = {
            "majority": float((maj == eval_y).to(torch.float64).mean()),
            "first_token": float((first == eval_y).to(torch.float64).mean()),
            "last_token": float((last == eval_y).to(torch.float64).mean()),
            "bag_naive_bayes": float((bag == eval_y).to(torch.float64).mean()),
        }
        accs["best_shortcut"] = max(accs[k] for k in
                                    ("first_token", "last_token", "bag_naive_bayes"))
        accs["examples"] = int(n)
        accs["length"] = int(length)
        out[str(int(length))] = accs
    return out
