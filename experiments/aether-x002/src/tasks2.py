"""perm32 benchmark (X001 construction, reused verbatim in distribution) plus a disjoint
wrong-operation generator for the genuinely-incorrect replacement control."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TaskSpec:
    name: str
    n_states: int
    ops: tuple[tuple[int, ...], ...]

    @property
    def n_ops(self) -> int:
        return len(self.ops)

    def step(self, op_id: int, state: int) -> int:
        return int(self.ops[int(op_id)][int(state)])

    def ops_array(self) -> np.ndarray:
        return np.asarray(self.ops, dtype=np.int64)


def _build(name: str, ops: list[np.ndarray], n: int) -> TaskSpec:
    for p in ops:
        if p.shape != (n,) or not np.array_equal(np.sort(p), np.arange(n)):
            raise ValueError(f"{name}: operation is not a bijection")
    tup = tuple(tuple(int(v) for v in p) for p in ops)
    if len(set(tup)) != len(tup):
        raise ValueError(f"{name}: duplicate operations")
    if any(all(int(p[s]) == s for s in range(n)) for p in ops):
        raise ValueError(f"{name}: identity operation included")
    return TaskSpec(name=name, n_states=n, ops=tup)


def make_perm32(seed: int = 20261207, n_ops: int = 8) -> TaskSpec:
    """Identical construction to X001 `tasks.make_perm32`: 8 random permutations of 32."""
    rng = np.random.default_rng(seed)
    ops: list[np.ndarray] = []
    seen: set[tuple[int, ...]] = set()
    while len(ops) < n_ops:
        p = rng.permutation(32).astype(np.int64)
        key = tuple(int(v) for v in p)
        if key in seen or np.array_equal(p, np.arange(32)):
            continue
        ops.append(p)
        seen.add(key)
    return _build("perm32", ops, 32)


WRONG_SEED = 777001


def make_wrong_ops(per_op_differences: int = 24) -> TaskSpec:
    """A disjoint permutation set, verified to differ from the correct op on >=24/32 states.

    X001's `wrong_perm` control regenerated the *same* permutations (default seed), so it
    never tested a wrong function. This generator is the corrected control.
    """
    correct = make_perm32()
    rng = np.random.default_rng(WRONG_SEED)
    ops: list[np.ndarray] = []
    seen: set[tuple[int, ...]] = set()
    while len(ops) < correct.n_ops:
        p = rng.permutation(32).astype(np.int64)
        k = len(ops)
        diffs = int(np.sum(p != correct.ops_array()[k]))
        key = tuple(int(v) for v in p)
        if key in seen or np.array_equal(p, np.arange(32)) or diffs < per_op_differences:
            continue
        ops.append(p)
        seen.add(key)
    return _build("wrong_ops", ops, 32)


def op_differences(correct: TaskSpec, wrong: TaskSpec) -> list[int]:
    c, w = correct.ops_array(), wrong.ops_array()
    return [int(np.sum(c[k] != w[k])) for k in range(correct.n_ops)]
