"""Versioned R1.E4 procedural tasks.

All generators use only the supplied torch.Generator. Inputs are complete executable
representations; labels are independently checked by reference.py. Length denotes
operation/column/walk length, except that program/routing also include a start token
and graph_walk includes its explicit graph prefix and delimiters.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import hashlib
from typing import Dict, Tuple

import torch

TASK_VERSION = "r1e4-task-v1"


@dataclass(frozen=True)
class TaskSpec:
    name: str
    version: str
    vocab_size: int
    num_classes: int
    order_sensitive: bool = True
    metadata: dict = field(default_factory=dict)


TASKS: Dict[str, TaskSpec] = {
    "perm_s3": TaskSpec("perm_s3", TASK_VERSION, 6, 3),
    "registers2": TaskSpec("registers2", TASK_VERSION, 7, 16),
    "program": TaskSpec("program", TASK_VERSION, 13, 8, metadata={"held_out_pairs": [[8, 10], [9, 12]]}),
    "context": TaskSpec("context", TASK_VERSION, 7, 5),
    "routing": TaskSpec("routing", TASK_VERSION, 22, 16, metadata={"oracle_families": 3}),
    "carry_chain": TaskSpec("carry_chain", TASK_VERSION, 5, 2),
    "add_width": TaskSpec("add_width", TASK_VERSION, 5, 4),
    "modarith": TaskSpec("modarith", TASK_VERSION, 14, 7),
    "multistep_arith": TaskSpec("multistep_arith", TASK_VERSION, 9, 9),
    "graph_walk": TaskSpec("graph_walk", TASK_VERSION, 7, 4, metadata={"default_nodes": 4}),
}

# Images of (0,1,2), written independently of generation logic in reference.py.
S3_PERMS: Tuple[Tuple[int, int, int], ...] = (
    (0, 1, 2), (1, 2, 0), (2, 0, 1),
    (0, 2, 1), (2, 1, 0), (1, 0, 2),
)


def get_task(name: str, **kwargs) -> TaskSpec:
    spec = TASKS[name]
    if name == "graph_walk" and "n_nodes" in kwargs:
        n = int(kwargs["n_nodes"])
        if n < 3 or n > 5:
            raise ValueError("graph_walk supports 3..5 nodes")
        spec = replace(spec, vocab_size=n + 3, num_classes=n,
                       metadata={**spec.metadata, "n_nodes": n})
    return spec


def _ints(rows, dtype=torch.int64):
    return torch.tensor(rows, dtype=dtype, device="cpu")


def _randint(n: int, high: int, rng: torch.Generator) -> int:
    return int(torch.randint(high, (1,), generator=rng).item())


def _perm(n: int, rng: torch.Generator):
    return torch.randperm(n, generator=rng).tolist()


def _graph(rows, n: int, walk: int, split: str, rng: torch.Generator):
    """Sample a non-self-loop two-out graph; train/eval parity is disjoint."""
    wanted_parity = 0 if split == "train" else 1
    for _ in range(10000):
        edges = []
        for node in range(n):
            choices = [v for v in range(n) if v != node]
            ai = _randint(1, len(choices), rng)
            bi = _randint(1, len(choices) - 1, rng)
            if bi >= ai:
                bi += 1
            a, b = choices[ai], choices[bi]
            if _randint(1, 2, rng):
                a, b = b, a
            edges.extend((a, b))
        code = hashlib.sha256(bytes(edges)).digest()[0] & 1
        if code == wanted_parity:
            break
    else:
        raise RuntimeError("unable to sample requested graph split")
    start = _randint(1, n, rng)
    instructions = [_randint(1, 2, rng) for _ in range(walk)]
    sep, op0 = n, n + 1
    rows.append(edges + [sep, start, sep] + [op0 + i for i in instructions])


def generate(task_name: str, n: int, length: int, rng: torch.Generator,
             split: str = "train", **kwargs):
    """Generate n examples. split='train' or 'eval' controls held-out structure."""
    if task_name not in TASKS:
        raise KeyError(task_name)
    if split not in {"train", "eval"}:
        raise ValueError("split must be train or eval")
    if n < 0 or length < 1:
        raise ValueError("n must be nonnegative and length positive")
    if task_name == "program" and split == "eval" and length < 2:
        raise ValueError("held-out program evaluation requires at least two operations")
    rows, labels = [], []
    for _ in range(n):
        if task_name == "perm_s3":
            row = [_randint(1, 6, rng) for _ in range(length)]
            state = 0
            for token in row:
                state = S3_PERMS[token][state]
            y = state
        elif task_name == "registers2":
            row = [_randint(1, 7, rng) for _ in range(length)]
            a = b = 0
            for op in row:
                if op == 0:
                    a = (a + 1) % 4
                elif op == 1:
                    b = (b + 1) % 4
                elif op == 2:
                    a, b = b, a
                elif op == 3:
                    b = a
                elif op == 4:
                    a = b
                elif op == 5:
                    if a == b:
                        a = (a + 1) % 4
                    else:
                        b = (b + 1) % 4
                else:
                    a = a ^ b
            y = 4 * a + b
        elif task_name == "program":
            held = {(8, 10), (9, 12)}
            for _attempt in range(10000):
                row = [_randint(1, 8, rng)] + [8 + _randint(1, 5, rng) for _ in range(length)]
                pairs = set(zip(row[1:-1], row[2:]))
                if (split == "train" and not pairs & held) or (split == "eval" and pairs & held):
                    break
            else:
                raise RuntimeError("unable to satisfy program split")
            state = row[0]
            for op in row[1:]:
                kind = op - 8
                if kind == 0:
                    state = (state + 1) % 8
                elif kind == 1:
                    state = (state + 3) % 8
                elif kind == 2:
                    state = (2 * state) % 8
                elif kind == 3:
                    state = state ^ 3
                else:
                    state = ((state << 1) | (state >> 2)) & 7
            y = state
        elif task_name == "context":
            # 0/1/2 establish add/multiply/xor mode; 3..6 supply operands 0..3.
            row = [_randint(1, 7, rng) for _ in range(length)]
            if not any(t < 3 for t in row):
                row[_randint(1, length, rng)] = _randint(1, 3, rng)
            state, mode = 0, 0
            for token in row:
                if token < 3:
                    mode = token
                else:
                    v = token - 3
                    if mode == 0:
                        state = (state + v) % 5
                    elif mode == 1:
                        state = (state * (v + 1)) % 5
                    else:
                        state = (state ^ v) % 5
            y = state
        elif task_name == "routing":
            row = [_randint(1, 16, rng)] + [16 + _randint(1, 6, rng) for _ in range(length)]
            state = row[0]
            for token in row[1:]:
                op = token - 16
                if op == 0:
                    state = (state + 1) % 16
                elif op == 1:
                    state = (state + 5) % 16
                elif op == 2:
                    state = (state * 5) % 16
                elif op == 3:
                    state = (state * 7) % 16
                elif op == 4:
                    state = state ^ 3
                else:
                    state = state ^ 5
            y = state
        elif task_name in {"carry_chain", "add_width"}:
            suffix = int(kwargs.get("suffix", 0))
            core = [_randint(1, 4, rng) for _ in range(length)]
            row = core + ([4] + [_randint(1, 4, rng) for _ in range(suffix)] if suffix else [])
            carry = 0
            msb = 0
            for token in core:
                a, b = token & 1, (token >> 1) & 1
                msb = a ^ b ^ carry
                carry = (a & b) | (a & carry) | (b & carry)
            y = carry if task_name == "carry_chain" else 2 * carry + msb
        elif task_name == "modarith":
            row = [_randint(1, 14, rng) for _ in range(length)]
            state = 0
            for token in row:
                if token < 7:
                    state = (state + token) % 7
                else:
                    state = (state * (token - 7)) % 7
            y = state
        elif task_name == "multistep_arith":
            row = [_randint(0, 9, rng) for _ in range(length)]
            state = 0
            for op in row:
                if op == 0:
                    state = (state + 1) % 9
                elif op == 1:
                    state = (state + 4) % 9
                elif op == 2:
                    state = (state + 8) % 9
                elif op == 3:
                    state = (2 * state) % 9
                elif op == 4:
                    state = (4 * state) % 9
                elif op == 5:
                    state = (state * state) % 9
                elif op == 6:
                    state = (3 * state + 1) % 9
                elif op == 7:
                    state = (7 * state + 2) % 9
                elif op == 8:
                    state = state // 2 if state % 2 == 0 else state + 1
                else:
                    raise ValueError("multistep_arith opcode")
            y = state
        elif task_name == "graph_walk":
            nodes = int(kwargs.get("n_nodes", 4))
            get_task(task_name, n_nodes=nodes)  # validates
            _graph(rows, nodes, length, split, rng)
            y = None  # solved below without duplicating generator loop state
            edges = rows[-1][:2 * nodes]
            state = rows[-1][2 * nodes + 1]
            for token in rows[-1][2 * nodes + 3:]:
                state = edges[2 * state + token - (nodes + 1)]
            y = state
        else:  # pragma: no cover - guarded by TASKS
            raise KeyError(task_name)
        if task_name != "graph_walk":
            rows.append(row)
        labels.append(y)
    return _ints(rows), _ints(labels)


def oracle_routes(task_name: str, row) -> list[int]:
    """Known operation-family routes for the routing reference, -1 for start."""
    if task_name != "routing":
        raise ValueError("oracle routes are defined only for routing")
    values = row.tolist() if hasattr(row, "tolist") else list(row)
    routes = [-1]
    for token in values[1:]:
        op = token - 16
        if op < 0:
            raise ValueError("invalid routing operation")
        routes.append(op // 2)
    return routes


def operation_slice(task_name: str, row: torch.Tensor, n_nodes: int = 4) -> slice:
    """Slice containing only operations for order-shuffle audits."""
    if task_name in {"program", "routing"}:
        return slice(1, None)
    if task_name == "graph_walk":
        return slice(2 * n_nodes + 3, None)
    if task_name in {"carry_chain", "add_width"}:
        values = row.tolist()
        if 4 in values:
            return slice(0, values.index(4))
    return slice(0, None)
