"""Frozen held-out split of the 1,024 register combinations (Phase C).

`SPLIT_SEED = 20261208`; algorithm: `numpy.random.default_rng(SPLIT_SEED)`
permutation of 0..1023, first 640 = train, next 192 = validation, last 192
= test. Guarantees asserted at construction and in tests:

- partitions are disjoint and cover all 1,024 combinations;
- every value 0..31 appears in train for BOTH registers;
- withheld fraction (validation+test) = 37.5% >= 25%;
- validation and test are disjoint (no test leakage into model selection).

Target-state overlap (for each op, the fraction of train-input targets that
land in each partition) is computed here and written into the manifest —
documented, never hidden. Unseen-combination generalization is thus
cleanly separated from unseen-value generalization (there is none here:
every individual value is trained).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import regops  # noqa: E402

SPLIT_SEED = 20261208
N_TRAIN, N_VAL, N_TEST = 640, 192, 192


def build_split() -> dict[str, list[int]]:
    rng = __import__("numpy").random.default_rng(SPLIT_SEED)
    perm = rng.permutation(regops.N_STATES).tolist()
    split = {
        "train": sorted(perm[:N_TRAIN]),
        "validation": sorted(perm[N_TRAIN:N_TRAIN + N_VAL]),
        "test": sorted(perm[N_TRAIN + N_VAL:]),
    }
    _assert_guarantees(split)
    return split


def _assert_guarantees(split: dict[str, list[int]]) -> None:
    tr, va, te = set(split["train"]), set(split["validation"]), set(split["test"])
    assert len(tr) + len(va) + len(te) == regops.N_STATES, "partitions must cover all states"
    assert not (tr & va) and not (tr & te) and not (va & te), "partitions must be disjoint"
    a_vals = {s // 32 for s in tr}
    b_vals = {s % 32 for s in tr}
    assert a_vals == set(range(32)), f"train missing register-A values: {set(range(32)) - a_vals}"
    assert b_vals == set(range(32)), f"train missing register-B values: {set(range(32)) - b_vals}"
    withheld = (len(va) + len(te)) / regops.N_STATES
    assert withheld >= 0.25, f"withheld fraction {withheld} < 25%"


def target_overlap(split: dict[str, list[int]]) -> dict:
    """Per op: where train-input targets land (documented overlap, not leakage:
    a train target may coincide with a withheld *input* combination; that is
    a property of the state space, recorded here explicitly)."""
    owner = {}
    for name in ("train", "validation", "test"):
        for s in split[name]:
            owner[s] = name
    out = {}
    for op in range(regops.N_OPS):
        counts = {"train": 0, "validation": 0, "test": 0}
        for s in split["train"]:
            counts[owner[regops.step(op, s)]] += 1
        out[str(op)] = {k: round(v / len(split["train"]), 4) for k, v in counts.items()}
    return out


def partition_of(split: dict[str, list[int]], state: int) -> str:
    s = int(state)
    for name in ("train", "validation", "test"):
        if s in set(split[name]):
            return name
    raise ValueError(f"state {s} not in any partition")


def manifest(split: dict[str, list[int]]) -> dict:
    return {
        "split_seed": SPLIT_SEED,
        "algorithm": "numpy default_rng(seed).permutation(1024); [:640]=train, [640:832]=validation, [832:]=test",
        "sizes": {k: len(v) for k, v in split.items()},
        "withheld_fraction": (len(split["validation"]) + len(split["test"])) / regops.N_STATES,
        "every_value_in_train_both_registers": True,
        "validation_test_disjoint": True,
        "target_overlap_train_inputs": target_overlap(split),
        "train": split["train"],
        "validation": split["validation"],
        "test": split["test"],
    }
