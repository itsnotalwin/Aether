"""A system of 8 independently trained per-operation modules over a frozen shared codebook.

Training is local (per module, MSE to the next-state codebook vector) — no global retraining,
no shared live state. Checkpoints are saved as .npz (weights + codebook) so the separate-
process worker loads identical bytes; SHA-256 hashes make replacement integrity auditable.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))  # sibling imports when run as script

import numpy as np
import torch

from codebook import diff_repr_seed, random_codebook, repr_id_of, shared_repr_seed
from models2 import MLP, make_module, module_weight_seed, replacement_weight_seed, state_dict_hash
from tasks2 import TaskSpec

STEPS = 2000
LR = 1e-3


def save_system(path: Path, modules: list[MLP], codebook: np.ndarray, meta: dict) -> str:
    arrays: dict[str, np.ndarray] = {"codebook": np.asarray(codebook, dtype=np.float64)}
    for k, m in enumerate(modules):
        arrays[f"m{k}.w1"] = m.fc1.weight.detach().cpu().numpy()
        arrays[f"m{k}.b1"] = m.fc1.bias.detach().cpu().numpy()
        arrays[f"m{k}.w2"] = m.fc2.weight.detach().cpu().numpy()
        arrays[f"m{k}.b2"] = m.fc2.bias.detach().cpu().numpy()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(path), **arrays)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    meta_path = path.with_suffix(".json")
    meta_path.write_text(json.dumps({**meta, "checkpoint_sha256": digest}, indent=1))
    return digest


def load_system(path: Path) -> tuple[list[MLP], np.ndarray, dict]:
    z = np.load(str(path))
    codebook = z["codebook"]
    modules: list[MLP] = []
    for k in range(8):
        m = MLP(codebook.shape[1])
        with torch.no_grad():
            m.fc1.weight.copy_(torch.from_numpy(z[f"m{k}.w1"]))
            m.fc1.bias.copy_(torch.from_numpy(z[f"m{k}.b1"]))
            m.fc2.weight.copy_(torch.from_numpy(z[f"m{k}.w2"]))
            m.fc2.bias.copy_(torch.from_numpy(z[f"m{k}.b2"]))
        m.eval()
        modules.append(m)
    meta = json.loads(path.with_suffix(".json").read_text())
    return modules, codebook, meta


def train_module(task: TaskSpec, codebook: np.ndarray, op_id: int, weight_seed: int,
                 steps: int = STEPS) -> MLP:
    """Local MSE training: codebook[s] -> codebook[P_k(s)] for all 32 states (full batch)."""
    torch.manual_seed(int(weight_seed))  # training RNG stream = weight stream only
    m = make_module(codebook.shape[1], weight_seed)
    opt = torch.optim.Adam(m.parameters(), lr=LR)
    x = torch.from_numpy(codebook).float()
    y_idx = torch.tensor([task.step(op_id, s) for s in range(task.n_states)], dtype=torch.long)
    y = x[y_idx]
    for _ in range(steps):
        opt.zero_grad()
        loss = torch.nn.functional.mse_loss(m(x), y)
        loss.backward()
        opt.step()
    m.eval()
    return m


def build_system(task: TaskSpec, system_seed: int, *, codebook: np.ndarray | None = None,
                 weight_seed_fn=None) -> tuple[list[MLP], np.ndarray, float]:
    """Train all 8 modules independently over the frozen shared codebook. Returns wall time."""
    t0 = time.perf_counter()
    cb = random_codebook(task.n_states, 16, shared_repr_seed(system_seed)) if codebook is None else codebook
    fn = weight_seed_fn or (lambda op: module_weight_seed(system_seed, op))
    modules = [train_module(task, cb, k, fn(k)) for k in range(task.n_ops)]
    return modules, cb, time.perf_counter() - t0


def module_hashes(modules: list[MLP]) -> list[str]:
    return [state_dict_hash(m) for m in modules]


def codebook_hash(codebook: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(codebook, dtype="<f4").tobytes()).hexdigest()


__all__ = [
    "build_system", "train_module", "save_system", "load_system", "module_hashes",
    "codebook_hash", "repr_id_of", "shared_repr_seed", "diff_repr_seed",
    "replacement_weight_seed",
]
