"""Independent pure-Python executable reference solvers for R1.E4.

Transition constants are intentionally restated here rather than imported from the
Tensor generator. These solvers parse rows directly and never call tasks.generate.
"""
from __future__ import annotations

import torch


def solve(task_name: str, row, **kwargs) -> int:
    x = row.tolist() if hasattr(row, "tolist") else list(row)
    if task_name == "perm_s3":
        # Independently written function table, indexed by current state.
        p = ((0, 1, 2), (1, 2, 0), (2, 0, 1),
             (0, 2, 1), (2, 1, 0), (1, 0, 2))
        s = 0
        for op in x:
            s = p[op][s]
        return s
    if task_name == "registers2":
        a = b = 0
        for op in x:
            if op == 0:
                a += 1
                a %= 4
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
            elif op == 6:
                a ^= b
            else:
                raise ValueError("register opcode")
        return 4 * a + b
    if task_name == "program":
        if len(x) < 2 or not 0 <= x[0] < 8:
            raise ValueError("program requires initial state")
        s = x[0]
        for token in x[1:]:
            op = token - 8
            if op == 0:
                s = (s + 1) % 8
            elif op == 1:
                s = (s + 3) % 8
            elif op == 2:
                s = (2 * s) % 8
            elif op == 3:
                s ^= 3
            elif op == 4:
                s = ((s << 1) | (s >> 2)) & 7
            else:
                raise ValueError("program opcode")
        return s
    if task_name == "context":
        s, mode = 0, 0
        for token in x:
            if token in (0, 1, 2):
                mode = token
                continue
            v = token - 3
            if not 0 <= v <= 3:
                raise ValueError("context operand")
            if mode == 0:
                s = (s + v) % 5
            elif mode == 1:
                s = (s * (v + 1)) % 5
            else:
                s = (s ^ v) % 5
        return s
    if task_name == "routing":
        s = x[0]
        if not 0 <= s < 16:
            raise ValueError("routing initial state")
        for token in x[1:]:
            op = token - 16
            if op == 0:
                s = (s + 1) % 16
            elif op == 1:
                s = (s + 5) % 16
            elif op == 2:
                s = (s * 5) % 16
            elif op == 3:
                s = (s * 7) % 16
            elif op == 4:
                s ^= 3
            elif op == 5:
                s ^= 5
            else:
                raise ValueError("routing opcode")
        return s
    if task_name in {"carry_chain", "add_width"}:
        c, final_sum = 0, 0
        for token in x:
            if token == 4:  # explicit end-of-operands delimiter
                break
            if token not in (0, 1, 2, 3):
                raise ValueError("column symbol")
            # Independent bit convention: low bit operand A, high bit operand B.
            a, b = token % 2, token // 2
            final_sum = (a + b + c) % 2
            c = 1 if a + b + c >= 2 else 0
        return c if task_name == "carry_chain" else 2 * c + final_sum
    if task_name == "modarith":
        s = 0
        for token in x:
            if 0 <= token < 7:
                s = (s + token) % 7
            elif 7 <= token < 14:
                s *= token - 7
                s %= 7
            else:
                raise ValueError("modular opcode")
        return s
    if task_name == "multistep_arith":
        s = 0
        for op in x:
            if op == 0:
                s = (s + 1) % 9
            elif op == 1:
                s = (s + 4) % 9
            elif op == 2:
                s = (s + 8) % 9
            elif op == 3:
                s = (2 * s) % 9
            elif op == 4:
                s = (4 * s) % 9
            elif op == 5:
                s = (s ** 2) % 9
            elif op == 6:
                s = (3 * s + 1) % 9
            elif op == 7:
                s = (7 * s + 2) % 9
            elif op == 8:
                s = s // 2 if s % 2 == 0 else s + 1
            else:
                raise ValueError("arithmetic opcode")
        return s
    if task_name == "graph_walk":
        n = int(kwargs.get("n_nodes", 4))
        expected = 2 * n + 3
        if len(x) < expected + 1 or x[2*n] != n or x[2*n+2] != n:
            raise ValueError("graph encoding/delimiter")
        edges = x[:2*n]
        if any(not 0 <= v < n for v in edges):
            raise ValueError("graph node")
        s = x[2*n+1]
        if not 0 <= s < n:
            raise ValueError("graph start")
        for token in x[2*n+3:]:
            choice = token - (n + 1)
            if choice not in (0, 1):
                raise ValueError("walk instruction")
            s = edges[2*s + choice]
        return s
    raise KeyError(task_name)


def validate_labels(task_name: str, x: torch.Tensor, y: torch.Tensor, **kwargs):
    predictions = [solve(task_name, row, **kwargs) for row in x]
    target = y.tolist()
    mismatches = [{"index": i, "expected": int(t), "reference": int(p)}
                  for i, (t, p) in enumerate(zip(target, predictions)) if int(t) != p]
    return {"task": task_name, "examples": len(target), "mismatches": len(mismatches),
            "exact": not mismatches and len(target) == len(x),
            "examples_of_mismatch": mismatches[:10]}
