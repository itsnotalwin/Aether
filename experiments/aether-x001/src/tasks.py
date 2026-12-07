"""Task generation and exact reference solvers for AETHER-X001.

A task is a finite set of states S = {0..N-1} and K deterministic bijections
P_k : S -> S. A program is a sequence of operation ids; execution is
s_{t+1} = P_{op_t}(s_t). The reference solvers here are used only to generate
labels and to score neural systems. They are never called by the neural runtime.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

# ---------------------------------------------------------------------------
# Task specification
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TaskSpec:
    """Immutable task description. Ops are stored as tuples so the spec is hashable."""

    name: str
    family: str
    n_states: int
    ops: tuple[tuple[int, ...], ...]
    description: str = ""

    @property
    def n_ops(self) -> int:
        return len(self.ops)

    def ops_array(self) -> np.ndarray:
        return np.asarray(self.ops, dtype=np.int64)

    # -- exact solvers ------------------------------------------------------
    def step(self, op_id: int, state: int) -> int:
        return int(self.ops[op_id][state])

    def solve(self, start: int, program: Iterable[int]) -> int:
        s = int(start)
        for op in program:
            s = int(self.ops[int(op)][s])
        return s

    def solve_batch(self, starts: np.ndarray, programs: np.ndarray) -> np.ndarray:
        """Vectorised exact solver. starts [B], programs [B, L] -> [B]."""
        ops = self.ops_array()
        states = np.asarray(starts, dtype=np.int64).copy()
        programs = np.asarray(programs, dtype=np.int64)
        for t in range(programs.shape[1]):
            states = ops[programs[:, t], states]
        return states

    def solve_padded(
        self, starts: np.ndarray, programs: np.ndarray, lengths: np.ndarray
    ) -> np.ndarray:
        """Exact solver for padded programs; only the first lengths[i] ops are applied."""
        ops = self.ops_array()
        states = np.asarray(starts, dtype=np.int64).copy()
        for t in range(programs.shape[1]):
            active = lengths > t
            if not np.any(active):
                break
            nxt = ops[programs[:, t], states]
            states = np.where(active, nxt, states)
        return states

    def trajectory(self, start: int, program: Iterable[int]) -> list[int]:
        """Full exact trajectory including the initial state (scoring only)."""
        s = int(start)
        out = [s]
        for op in program:
            s = int(self.ops[int(op)][s])
            out.append(s)
        return out


# ---------------------------------------------------------------------------
# Generators
# ---------------------------------------------------------------------------


def _perm_ok(p: np.ndarray, n: int) -> bool:
    return p.shape == (n,) and np.array_equal(np.sort(p), np.arange(n))


def _build_spec(name: str, family: str, ops: list[np.ndarray], n: int, description: str) -> TaskSpec:
    for p in ops:
        if not _perm_ok(p, n):
            raise ValueError(f"{name}: operation is not a bijection")
    tup = tuple(tuple(int(v) for v in p) for p in ops)
    if len(set(tup)) != len(tup):
        raise ValueError(f"{name}: duplicate operations")
    if any(all(int(p[s]) == s for s in range(n)) for p in ops):
        raise ValueError(f"{name}: identity operation included")
    return TaskSpec(name=name, family=family, n_states=n, ops=tup, description=description)


def make_perm32(seed: int = 20261207, n_ops: int = 8) -> TaskSpec:
    """Eight uniform random permutations of 32 states (arbitrary structure)."""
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
    return _build_spec("perm32", "random_permutation", ops, 32, "8 arbitrary permutations of 32 states")


def make_affine32(n_ops: int = 8) -> TaskSpec:
    """Affine maps s -> a*s + b (mod 32), a odd. Algebraically structured."""
    pairs = [(3, 1), (5, 2), (7, 5), (9, 3), (11, 7), (13, 11), (15, 13), (17, 19)][:n_ops]
    ops = []
    for a, b in pairs:
        p = np.asarray([(a * s + b) % 32 for s in range(32)], dtype=np.int64)
        ops.append(p)
    return _build_spec("affine32", "affine_mod", ops, 32, "8 affine bijections s -> a*s+b mod 32")


def make_cond32() -> TaskSpec:
    """Context-dependent piecewise bijections on 32 states."""
    def block_rot(block: int, r: int) -> np.ndarray:
        return np.asarray(
            [(s // block) * block + (s % block + r) % block for s in range(32)], dtype=np.int64
        )

    def block_rev(block: int) -> np.ndarray:
        return np.asarray([(s // block) * block + (block - 1 - s % block) for s in range(32)], dtype=np.int64)

    half_swap = np.asarray([(s + 16) % 32 for s in range(32)], dtype=np.int64)
    half_rev = np.asarray([15 - s if s < 16 else 47 - s for s in range(32)], dtype=np.int64)
    parity_swap = np.asarray([s ^ 1 for s in range(32)], dtype=np.int64)
    even_shift = np.asarray([(s + 2) % 32 if s % 2 == 0 else s for s in range(32)], dtype=np.int64)
    ops = [
        block_rot(8, 1),
        block_rot(8, 3),
        block_rev(8),
        half_swap,
        half_rev,
        parity_swap,
        even_shift,
        block_rot(16, 5),
    ]
    return _build_spec("cond32", "conditional", ops, 32, "8 piecewise/block bijections on 32 states")


def make_reg64() -> TaskSpec:
    """Two 3-bit registers encoded as s = 8*a + b."""
    ops = []
    for s in range(64):
        a, b = divmod(s, 8)
        ops.append([0] * 0)  # placeholder replaced below

    def build(fn) -> np.ndarray:
        out = np.empty(64, dtype=np.int64)
        for s in range(64):
            a, b = divmod(s, 8)
            na, nb = fn(a, b)
            out[s] = 8 * (na % 8) + (nb % 8)
        return out

    ops = [
        build(lambda a, b: (a + 1, b)),
        build(lambda a, b: (a, b + 1)),
        build(lambda a, b: (a - 1, b)),
        build(lambda a, b: (a, b - 1)),
        build(lambda a, b: (b, a)),
        build(lambda a, b: (a + b, b)),
        build(lambda a, b: (a, a + b)),
        build(lambda a, b: (b, a + 1)),
    ]
    return _build_spec("reg64", "multi_register", ops, 64, "two 3-bit registers, 8 register operations")


TASK_BUILDERS = {
    "perm32": make_perm32,
    "affine32": make_affine32,
    "cond32": make_cond32,
    "reg64": make_reg64,
}


def make_task(name: str) -> TaskSpec:
    return TASK_BUILDERS[name]()


# ---------------------------------------------------------------------------
# Program generation and validation
# ---------------------------------------------------------------------------


def sample_programs(rng: np.random.Generator, n: int, length: int, n_ops: int) -> np.ndarray:
    return rng.integers(0, n_ops, size=(n, length), dtype=np.int64)


def sample_programs_mixed(
    rng: np.random.Generator, n: int, max_length: int, n_ops: int
) -> tuple[np.ndarray, np.ndarray]:
    """Padded programs plus their true lengths, lengths uniform in 1..max_length."""
    lengths = rng.integers(1, max_length + 1, size=n, dtype=np.int64)
    programs = rng.integers(0, n_ops, size=(n, max_length), dtype=np.int64)
    return programs, lengths


def program_key(program: Iterable[int], base: int = 8) -> int:
    """Stable rolling hash of an op-id sequence (for seen-composition accounting)."""
    mod = (1 << 61) - 1
    h = 0
    for op in program:
        h = (h * base + int(op) + 1) % mod
    return int(h)


def coverage_split(n_states: int, n_train: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_states)
    train = np.sort(perm[:n_train])
    held = np.sort(perm[n_train:])
    return train, held


def validate_task(task: TaskSpec, n_programs: int = 4000, seed: int = 7) -> dict:
    """Independent structural checks plus order sensitivity."""
    n = task.n_states
    ops = task.ops_array()
    k = task.n_ops
    bijections = [bool(_perm_ok(ops[i], n)) for i in range(k)]
    distinct = len({tuple(int(v) for v in ops[i]) for i in range(k)}) == k
    identities = [bool(np.array_equal(ops[i], np.arange(n))) for i in range(k)]

    noncomm_pairs = 0
    total_pairs = 0
    for i in range(k):
        for j in range(i + 1, k):
            total_pairs += 1
            if not np.array_equal(ops[i][ops[j]], ops[j][ops[i]]):
                noncomm_pairs += 1

    rng = np.random.default_rng(seed)
    programs = sample_programs(rng, n_programs, 4, k)
    starts = rng.integers(0, n, size=n_programs, dtype=np.int64)
    fwd = task.solve_batch(starts, programs)
    rev = task.solve_batch(starts, programs[:, ::-1])
    order_sensitivity = float(np.mean(fwd != rev))

    # solver cross-check: direct function composition vs permutation-matrix composition
    mats = np.stack([np.eye(n, dtype=np.int64)[p] for p in ops])  # [K, N, N], row s = e_{P(s)}
    onehot = np.eye(n, dtype=np.int64)[starts]  # [B, N]
    for t in range(programs.shape[1]):
        onehot = np.einsum("bn,bnm->bm", onehot, mats[programs[:, t]])
    mat_states = np.argmax(onehot, axis=1)
    solver_agreement = float(np.mean(mat_states == fwd))

    # reachability (transitive group action on states, BFS with all generators)
    seen = {0}
    frontier = [0]
    while frontier:
        s = frontier.pop()
        for i in range(k):
            t = int(ops[i][s])
            if t not in seen:
                seen.add(t)
                frontier.append(t)
    transitive = len(seen) == n

    # cycle structure summary
    cycles = []
    for i in range(k):
        visited = [False] * n
        lens = []
        for s in range(n):
            if not visited[s]:
                cur, ln = s, 0
                while not visited[cur]:
                    visited[cur] = True
                    cur = int(ops[i][cur])
                    ln += 1
                lens.append(ln)
        cycles.append(sorted(lens, reverse=True)[:5])

    return {
        "task": task.name,
        "family": task.family,
        "n_states": n,
        "n_ops": k,
        "bijections": all(bijections),
        "distinct_ops": distinct,
        "identity_ops": int(sum(identities)),
        "noncommuting_pairs": noncomm_pairs,
        "total_pairs": total_pairs,
        "order_sensitivity_length4": order_sensitivity,
        "solver_agreement": solver_agreement,
        "transitive_group_action": transitive,
        "top_cycles": cycles,
    }
