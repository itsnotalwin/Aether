"""Held-out evaluation: end-to-end accuracy, per-hop accuracy, module accuracy."""
from __future__ import annotations

import time

import numpy as np
import torch

from latent_codecs import nearest_code


def build_testset(task, lengths=(1, 4, 8, 16, 32, 64, 128), n_per_length: int = 256,
                  seed: int = 909090) -> dict:
    rng = np.random.default_rng(seed)
    out = {}
    for length in lengths:
        programs = rng.integers(0, task.n_ops, size=(n_per_length, length), dtype=np.int64)
        starts = rng.integers(0, task.n_states, size=n_per_length, dtype=np.int64)
        targets = task.solve_batch(starts, programs)
        out[int(length)] = {"programs": programs, "starts": starts, "targets": targets}
    return out


def true_trajectories(task, starts: np.ndarray, programs: np.ndarray) -> np.ndarray:
    """[B, L+1] exact states, including the start. Used only for scoring."""
    ops = task.ops_array()
    states = np.asarray(starts, dtype=np.int64).copy()
    out = [states.copy()]
    for t in range(programs.shape[1]):
        states = ops[programs[:, t], states]
        out.append(states.copy())
    return np.stack(out, axis=1)


def eval_system(system, testset: dict, **run_kwargs) -> dict:
    result = {}
    for length, data in testset.items():
        t0 = time.perf_counter()
        out = system.run_batch(data["programs"], data["starts"], **run_kwargs)
        dt = time.perf_counter() - t0
        pred = np.asarray(out["pred"])
        acc = float(np.mean(pred == data["targets"]))
        traj = true_trajectories(system.task, data["starts"], data["programs"])
        hop = out["hop_pred"]
        hop_acc = [float(np.mean(hop[:, t] == traj[:, t + 1])) for t in range(length)]
        result[str(length)] = {
            "acc": acc,
            "n": int(len(data["starts"])),
            "mean_hop_acc": float(np.mean(hop_acc)),
            "hop_acc": hop_acc,
            "infer_seconds": float(dt),
        }
    return result


def eval_joint(model, task, testset: dict, logit_scale: float = 10.0) -> dict:
    result = {}
    model.eval()
    for length, data in testset.items():
        programs = torch.tensor(data["programs"], dtype=torch.long)
        starts = torch.tensor(data["starts"], dtype=torch.long)
        lengths = torch.full((programs.shape[0],), length, dtype=torch.long)
        t0 = time.perf_counter()
        with torch.no_grad():
            x, c = model(programs, starts, lengths)
            pred = torch.argmax(logit_scale * (x @ c.t()), dim=1).numpy()
            # per-hop decode, same forward loop but collecting states
            hop = joint_hops(model, programs, starts, lengths, logit_scale)
        dt = time.perf_counter() - t0
        traj = true_trajectories(task, data["starts"], data["programs"])
        hop_acc = [float(np.mean(hop[:, t] == traj[:, t + 1])) for t in range(length)]
        result[str(length)] = {
            "acc": float(np.mean(pred == data["targets"])),
            "n": int(len(data["starts"])),
            "mean_hop_acc": float(np.mean(hop_acc)),
            "hop_acc": hop_acc,
            "infer_seconds": float(dt),
        }
    return result


def joint_hops(model, programs: torch.Tensor, starts: torch.Tensor, lengths: torch.Tensor,
               logit_scale: float = 10.0) -> np.ndarray:
    """Per-hop decoded states for the joint model (scoring only)."""
    c = model.code()
    x = c[starts]
    b, l = programs.shape
    out = np.zeros((b, l), dtype=np.int64)
    for t in range(l):
        active = lengths > t
        new_x = x.clone()
        for k in range(model.n_ops):
            idx = ((programs[:, t] == k) & active).nonzero(as_tuple=True)[0]
            if idx.numel():
                new_x[idx] = model.cores[k](x[idx])
        x = torch.where(active[:, None], new_x, x)
        pred = torch.argmax(logit_scale * (x @ c.t()), dim=1).numpy()
        out[:, t] = pred
    return out


def joint_module_accuracy(model, task) -> list[float]:
    """Single-step accuracy of each joint core from its learned codebook entries."""
    c = model.code()
    ops = task.ops_array()
    accs = []
    with torch.no_grad():
        for k in range(model.n_ops):
            states = torch.arange(task.n_states)
            x = c[states]
            y = model.cores[k](x)
            pred = torch.argmax(y @ c.t(), dim=1).numpy()
            accs.append(float(np.mean(pred == ops[k])))
    return accs
