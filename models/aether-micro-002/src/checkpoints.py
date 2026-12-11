"""Reliable checkpointing for AETHER-M002.

Two distinct artifacts:
1. Training checkpoints (trusted-local pickle via torch.save): model +
   optimizer + RNG + stream cursor + LR-schedule configuration + full
   configuration identity + data provenance + historical best validation.
   Written atomically (same-directory temp file + os.replace) so an
   interrupted write never corrupts the previous checkpoint.
2. Inference weights (weights-only): a dict of tensors plus scalar/string
   metadata only, loadable with `torch.load(..., weights_only=True)`.
   Optimizer/scheduler/stream state are deliberately excluded.

Resume validation: a training checkpoint records a canonical JSON hash of the
full run configuration identity (arch, model config, optimizer, schedule,
data source ids/splits, seed, budget milestones). Loading for resume checks
that hash and arch before touching any state; mismatches raise.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

import torch


def config_identity(run_identity: dict) -> str:
    """Stable SHA-256 over the canonical JSON of a run-identity dict."""
    blob = json.dumps(run_identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _atomic_torch_save(payload: dict, path: Path) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        torch.save(payload, tmp)
        # fsync the file before the rename so a crash cannot leave a torn file.
        with open(tmp, "r+b") as f:
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _rng_state_dict() -> dict:
    return {
        "torch_rng_state": torch.get_rng_state(),
        "torch_cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def _restore_rng_state(state: dict) -> None:
    if state.get("torch_rng_state") is not None:
        torch.set_rng_state(state["torch_rng_state"])
    cuda_states = state.get("torch_cuda_rng_state")
    if cuda_states is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(cuda_states)


def save_training_checkpoint(
    path: Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    arch: str,
    model_config: dict,
    run_identity: dict,
    step: int,
    train_bytes: int,
    seed: int,
    stream_cursor: dict | None,
    metrics: dict,
    best_val_bits_per_byte: float,
    scheduler_state: dict | None = None,
    data_provenance: dict | None = None,
) -> str:
    """Atomically save a resumable training checkpoint; returns SHA-256."""
    payload = {
        "format": "aether-m002-training-v1",
        "arch": arch,
        "model_config": model_config,
        "run_identity": run_identity,
        "config_identity_sha256": config_identity(run_identity),
        "state_dict": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler_state,
        "step": int(step),
        "train_bytes": int(train_bytes),
        "seed": int(seed),
        "stream_cursor": stream_cursor,
        "rng_state": _rng_state_dict(),
        "metrics": metrics,
        "best_val_bits_per_byte": float(best_val_bits_per_byte),
        "data_provenance": data_provenance or {},
    }
    return _atomic_torch_save(payload, Path(path))


def save_inference_weights(
    path: Path,
    *,
    model: torch.nn.Module,
    arch: str,
    model_config: dict,
    metadata: dict,
) -> str:
    """Save weights-only inference export (no optimizer/cursor/pickle objects).

    Only tensors, strings, numbers, booleans, lists/dicts of those are stored,
    so the file loads under weights_only=True.
    """
    payload = {
        "format": "aether-m002-inference-v1",
        "arch": str(arch),
        "model_config": {k: (list(v) if isinstance(v, tuple) else v)
                         for k, v in dict(model_config).items()},
        "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        "metadata": _weights_only_safe(metadata),
    }
    return _atomic_torch_save(payload, Path(path))


def _weights_only_safe(value):
    if isinstance(value, dict):
        return {str(k): _weights_only_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_weights_only_safe(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def load_training_checkpoint(path: Path, *, expected_identity: dict | None = None,
                             expected_arch: str | None = None) -> dict:
    """Load a training checkpoint, validating identity/arch when requested."""
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or payload.get("format") != "aether-m002-training-v1":
        raise ValueError(f"{path}: not an AETHER-M002 training checkpoint")
    if expected_arch is not None and payload.get("arch") != expected_arch:
        raise ValueError(
            f"resume arch mismatch: checkpoint={payload.get('arch')} expected={expected_arch}"
        )
    if expected_identity is not None:
        want = config_identity(expected_identity)
        got = payload.get("config_identity_sha256")
        if got != want:
            raise ValueError(
                "resume configuration identity mismatch: "
                f"checkpoint={got} expected={want}"
            )
    if payload.get("config_identity_sha256") != config_identity(payload.get("run_identity", {})):
        raise ValueError("checkpoint config identity hash does not match its run_identity")
    return payload


def restore_training_state(payload: dict, model: torch.nn.Module,
                           optimizer: torch.optim.Optimizer | None = None) -> None:
    model.load_state_dict(payload["state_dict"])
    if optimizer is not None and payload.get("optimizer_state") is not None:
        optimizer.load_state_dict(payload["optimizer_state"])
    rng = payload.get("rng_state") or {}
    if isinstance(rng, dict) and "torch_rng_state" in rng:
        _restore_rng_state(rng)
    elif rng:
        torch.set_rng_state(rng)  # legacy bare ByteTensor form


def load_inference_weights(path: Path) -> dict:
    """Load a weights-only inference export (never unpickles arbitrary code)."""
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("format") != "aether-m002-inference-v1":
        raise ValueError(f"{path}: not an AETHER-M002 weights-only inference file")
    return payload
