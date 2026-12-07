"""Per-operation neural modules with explicitly seeded, stream-separated initialization."""
from __future__ import annotations

import hashlib

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)


class MLP(nn.Module):
    """One operation module: R^d -> R^h -> R^d (X001 architecture, unchanged)."""

    def __init__(self, d: int, h: int = 128):
        super().__init__()
        self.fc1 = nn.Linear(d, h)
        self.fc2 = nn.Linear(h, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


def make_module(d: int, weight_seed: int, h: int = 128) -> MLP:
    """Module whose weight init comes solely from `weight_seed` (representation stream-free)."""
    g = torch.Generator().manual_seed(int(weight_seed))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(weight_seed))
        m = MLP(d, h)
    # Re-drawn under the explicit generator for exact reproducibility across runs.
    with torch.no_grad():
        for lin in (m.fc1, m.fc2):
            nn.init.kaiming_uniform_(lin.weight, generator=g)
            nn.init.uniform_(lin.bias, -0.1, 0.1, generator=g)
    _ = g
    return m


def module_weight_seed(system_seed: int, op_id: int) -> int:
    return 100000 * (system_seed + 1) + 1000 * op_id + 17


def replacement_weight_seed(system_seed: int, op_id: int, salt: int = 9000) -> int:
    """Fresh weight stream for replacement modules (same codebook, new weights)."""
    return salt * 100000 + 1000 * (system_seed + 1) + 1000 * op_id + 17


def state_dict_hash(module: nn.Module) -> str:
    """SHA-256 over serialized parameters: verifies untouched weights stay bit-identical."""
    h = hashlib.sha256()
    for p in module.parameters():
        h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()
