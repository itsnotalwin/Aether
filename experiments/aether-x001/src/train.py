"""Training routines: independent modules, joint baseline, adapters."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from models import LinearAdapter, MLPAdapter


def set_torch_seed(seed: int) -> None:
    torch.manual_seed(int(seed))
    np.random.seed(int(seed) % (2 ** 32 - 1))


def train_mlp(
    module: torch.nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    steps: int,
    batch: int = 32,
    lr: float = 1e-3,
    seed: int = 0,
    weight_decay: float = 0.0,
    input_noise: float = 0.0,
) -> dict:
    """Local single-step training. No other module is in the graph."""
    opt = torch.optim.Adam(module.parameters(), lr=lr, weight_decay=weight_decay)
    gen = torch.Generator().manual_seed(int(seed))
    n = x.shape[0]
    bs = min(batch, n)
    losses = []
    module.train()
    for _ in range(steps):
        if bs < n:
            idx = torch.randperm(n, generator=gen)[:bs]
        else:
            idx = torch.arange(n)
        xb, yb = x[idx], y[idx]
        if input_noise > 0:
            xb = xb + input_noise * torch.randn(xb.shape, generator=gen)
        loss = F.mse_loss(module(xb), yb)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    module.eval()
    with torch.no_grad():
        final = float(F.mse_loss(module(x), y))
    return {"steps": int(steps), "final_loss": final, "first_loss": losses[0] if losses else None,
            "last10_loss": float(np.mean(losses[-10:])) if losses else None}


def train_joint(
    model: torch.nn.Module,
    task,
    pool_programs: torch.Tensor,
    pool_starts: torch.Tensor,
    pool_lengths: torch.Tensor,
    pool_targets: torch.Tensor,
    steps: int,
    batch: int = 64,
    lr: float = 1e-3,
    seed: int = 0,
    logit_scale: float = 10.0,
    eval_programs: torch.Tensor | None = None,
    eval_starts: torch.Tensor | None = None,
    eval_lengths: torch.Tensor | None = None,
    eval_targets: torch.Tensor | None = None,
) -> dict:
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    gen = torch.Generator().manual_seed(int(seed))
    n = pool_programs.shape[0]
    bs = min(batch, n)
    losses = []
    model.train()
    for _ in range(steps):
        idx = torch.randperm(n, generator=gen)[:bs]
        x, c = model(pool_programs[idx], pool_starts[idx], pool_lengths[idx])
        logits = logit_scale * (x @ c.t())
        loss = F.cross_entropy(logits, pool_targets[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    model.eval()
    train_acc = None
    if eval_programs is not None:
        with torch.no_grad():
            x, c = model(eval_programs, eval_starts, eval_lengths)
            pred = torch.argmax(x @ c.t(), dim=1)
            train_acc = float((pred == eval_targets).float().mean())
    return {"steps": int(steps), "final_loss": float(np.mean(losses[-10:])) if losses else None,
            "first_loss": losses[0] if losses else None, "train_acc": train_acc}


def fit_linear_adapter(x: np.ndarray, y: np.ndarray, ridge: float = 1e-6,
                       bias: bool = False) -> LinearAdapter:
    """Closed-form ridge least squares; deterministic.

    With bias=False a d x d linear map is determined exactly by d spanning anchors,
    which is the natural model for a rotation between two codebooks. A bias term
    would require d+1 anchors and is therefore off by default.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    d = x.shape[1]
    if bias:
        x1 = np.concatenate([x, np.ones((x.shape[0], 1))], axis=1)
    else:
        x1 = x
    a = x1.T @ x1 + ridge * np.eye(x1.shape[1])
    b = x1.T @ y
    w = np.linalg.solve(a, b)
    adapter = LinearAdapter(d, bias=bias)
    with torch.no_grad():
        adapter.lin.weight.copy_(torch.tensor(w[:d].T, dtype=torch.float32))
        if bias:
            adapter.lin.bias.copy_(torch.tensor(w[d], dtype=torch.float32))
    adapter.eval()
    return adapter


def fit_mlp_adapter(x: np.ndarray, y: np.ndarray, steps: int = 300, seed: int = 0,
                    lr: float = 1e-2) -> MLPAdapter:
    x = torch.tensor(np.asarray(x), dtype=torch.float32)
    y = torch.tensor(np.asarray(y), dtype=torch.float32)
    d = x.shape[1]
    adapter = MLPAdapter(d, h=64)
    opt = torch.optim.Adam(adapter.parameters(), lr=lr, weight_decay=1e-6)
    adapter.train()
    for _ in range(steps):
        loss = F.mse_loss(adapter(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    adapter.eval()
    return adapter
