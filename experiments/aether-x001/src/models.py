"""Tiny neural modules, the joint baseline, adapters and learnable frames."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    """One-hidden-layer module: R^d -> R^h -> R^d."""

    def __init__(self, d: int, h: int = 128):
        super().__init__()
        self.fc1 = nn.Linear(d, h)
        self.fc2 = nn.Linear(h, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


class JointModel(nn.Module):
    """X1: learned codebook plus per-operation MLP cores, trained end to end."""

    def __init__(self, n_states: int, d: int, n_ops: int, h: int = 128):
        super().__init__()
        self.n_states = n_states
        self.d = d
        self.n_ops = n_ops
        self.codebook = nn.Parameter(torch.randn(n_states, d) / (d ** 0.5))
        self.cores = nn.ModuleList([MLP(d, h) for _ in range(n_ops)])

    def code(self) -> torch.Tensor:
        return F.normalize(self.codebook, dim=1)

    def forward(self, programs: torch.Tensor, starts: torch.Tensor, lengths: torch.Tensor | None = None):
        c = self.code()
        x = c[starts]
        b, l = programs.shape
        if lengths is None:
            lengths = torch.full((b,), l, dtype=torch.long, device=programs.device)
        for t in range(l):
            active = lengths > t
            new_x = x.clone()
            for k in range(self.n_ops):
                idx = ((programs[:, t] == k) & active).nonzero(as_tuple=True)[0]
                if idx.numel():
                    new_x[idx] = self.cores[k](x[idx])
            x = torch.where(active[:, None], new_x, x)
        return x, c

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


class LinearAdapter(nn.Module):
    def __init__(self, d: int, bias: bool = False):
        super().__init__()
        self.lin = nn.Linear(d, d, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin(x)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


class MLPAdapter(nn.Module):
    def __init__(self, d: int, h: int = 64):
        super().__init__()
        self.net = MLP(d, h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


class LearnableFrame(nn.Module):
    """Orthogonal frame R = exp(A - A^T), used by the X6 coordination variant."""

    def __init__(self, d: int):
        super().__init__()
        self.a = nn.Parameter(torch.randn(d, d) * 0.02)

    def matrix(self) -> torch.Tensor:
        skew = self.a - self.a.t()
        return torch.matrix_exp(skew)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
