"""Independently implemented cross-check solver for the register benchmark.

Written from the frozen op *specifications* using a deliberately different
decomposition (bitwise ripple-carry adders, branchless conditional select)
so that agreement with
`regops.step` over all 8×1,024 transitions is genuine independent evidence,
not a copy. Used only in tests/verification — never in runtime paths.
"""
from __future__ import annotations

MASK = 0x1F  # 5 bits


def _inc5(x: int) -> int:
    # increment by ripple-carry adding 1 (NOT a rotate — rotates multiply)
    return _add5(x, 1)


def _dec5(x: int) -> int:
    return _add5(x, 31)  # -1 mod 32


def _add5(x: int, y: int) -> int:
    # bitwise ripple-carry addition mod 32
    carry = 0
    total = 0
    for bit in range(5):
        xb = (x >> bit) & 1
        yb = (y >> bit) & 1
        total |= (xb ^ yb ^ carry) << bit
        carry = (xb & yb) | (carry & (xb ^ yb))
    return total & MASK


def step_alt(op_id: int, state: int) -> int:
    hi = (int(state) >> 5) & MASK   # a = s // 32
    lo = int(state) & MASK          # b = s % 32
    op = int(op_id)
    a, b = hi, lo
    if op == 0:
        a = _inc5(a)
    elif op == 1:
        a = _dec5(a)
    elif op == 2:
        b = _inc5(b)
    elif op == 3:
        b = _dec5(b)
    elif op == 4:
        a, b = lo, hi
    elif op == 5:
        a = _add5(a, b)
    elif op == 6:
        b = _add5(hi, lo)
    elif op == 7:
        # branchless: if b>=16 (top bit set) increment a, else increment b
        cond = (b >> 4) & 1
        a = _inc5(a) if cond else a
        b = b if cond else _inc5(b)
    else:
        raise ValueError(f"op_id {op_id} outside [0, 8)")
    return ((a & MASK) << 5) | (b & MASK)
