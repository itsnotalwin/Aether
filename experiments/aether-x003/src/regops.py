"""Frozen X003 register benchmark (Phase C) + primary reference solver.

State: two independent registers `a, b ∈ {0..31}`; 1,024 combinations.
State index `s = 32*a + b`. Eight ops (frozen in EXPERIMENT-PLAN.md):

  0 INC_A      ((a+1)%32, b)
  1 DEC_A      ((a-1)%32, b)
  2 INC_B      (a, (b+1)%32)
  3 DEC_B      (a, (b-1)%32)
  4 SWAP       (b, a)
  5 ADD_B_TO_A ((a+b)%32, b)
  6 ADD_A_TO_B (a, (a+b)%32)
  7 COND_INC   ((a+1)%32, b) if b>=16 else (a, (b+1)%32)

All eight are deterministic functions on the 1,024-state space. Seven are
bijections; COND_INC is many-to-one at the b=15/16 boundary ((a,15) and
(a-1,16) both map to (a,16)) — a deliberate non-invertible conditional,
which also makes it the hardest op to represent near that boundary.
This module is the **scoring-side** reference: it generates training
targets for train-partition inputs and computes expected answers at
evaluation. It is never callable from runtime/model code paths.
"""
from __future__ import annotations

N_VALUES = 32
N_STATES = N_VALUES * N_VALUES  # 1024
N_OPS = 8

OP_NAMES = (
    "INC_A", "DEC_A", "INC_B", "DEC_B", "SWAP", "ADD_B_TO_A", "ADD_A_TO_B", "COND_INC",
)


def split_state(s: int) -> tuple[int, int]:
    s = int(s)
    return s // N_VALUES, s % N_VALUES


def join_state(a: int, b: int) -> int:
    return N_VALUES * int(a) + int(b)


def step(op_id: int, state: int) -> int:
    """Primary solver: apply op `op_id` to `state` by direct formula."""
    a, b = split_state(state)
    op = int(op_id)
    if op == 0:    # INC_A
        a = (a + 1) % 32
    elif op == 1:  # DEC_A
        a = (a - 1) % 32
    elif op == 2:  # INC_B
        b = (b + 1) % 32
    elif op == 3:  # DEC_B
        b = (b - 1) % 32
    elif op == 4:  # SWAP
        a, b = b, a
    elif op == 5:  # ADD_B_TO_A
        a = (a + b) % 32
    elif op == 6:  # ADD_A_TO_B
        b = (a + b) % 32
    elif op == 7:  # COND_INC
        if b >= 16:
            a = (a + 1) % 32
        else:
            b = (b + 1) % 32
    else:
        raise ValueError(f"op_id {op_id} outside [0, {N_OPS})")
    return join_state(a, b)


def step_pair(op_id: int, a: int, b: int) -> tuple[int, int]:
    return split_state(step(op_id, join_state(a, b)))


def run_program(start: int, ops) -> int:
    s = int(start)
    for op in ops:
        s = step(int(op), s)
    return s


def trajectory(start: int, ops) -> list[int]:
    """Full symbolic state trajectory incl. start (scoring-side only)."""
    out = [int(start)]
    s = int(start)
    for op in ops:
        s = step(int(op), s)
        out.append(s)
    return out


def symbolic_storage_bytes() -> dict:
    """D5 cost basis: the formulas need only a handful of constants.
    Counted honestly as the parameter block of step() (8 op ids + modulus
    + threshold), rounded up to a 32-byte constant block. No table."""
    return {"constants_bytes": 32, "note": "formula constants only; no transition table"}


def noncommutativity_witness() -> list[tuple[tuple[int, int], tuple[int, int]]]:
    """States where op5-then-op6 differs from op6-then-op5 (frozen witness set)."""
    out = []
    for s in range(N_STATES):
        lhs = step(6, step(5, s))
        rhs = step(5, step(6, s))
        if lhs != rhs:
            out.append(((5, 6), lhs))
            out.append(((6, 5), rhs))
    return out
