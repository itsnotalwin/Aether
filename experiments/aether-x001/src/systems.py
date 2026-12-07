"""Independent module assemblies and the neural runtime (no symbolic state inside)."""
from __future__ import annotations

import zlib

import numpy as np
import torch

from latent_codecs import codebook_id, nearest_code, random_codebook, random_orthogonal, ring_codebook
from models import MLP
from packets import quantize_dequantize


class NeuralSystem:
    """A set of independently trained modules plus their codecs.

    modes:
      shared         - one frozen codebook for every module (X3)
      shared_struct  - one smooth ring codebook (X3 variant)
      private_random - independent frozen input/output codebooks per module (X2)
      private_frame  - one private orthogonal frame per module (X2 structured)
    """

    def __init__(self, task, mode: str, d: int = 16, h: int = 128, seed: int = 0,
                 codebook_kind: str = "random"):
        self.task = task
        self.mode = mode
        self.d = int(d)
        self.h = int(h)
        self.seed = int(seed)
        n, k = task.n_states, task.n_ops
        if codebook_kind == "ring":
            canonical = ring_codebook(n, self.d)
        else:
            canonical = random_codebook(n, self.d, seed=1000 + seed)
        self.canonical = canonical

        if mode == "shared":
            self.codecs_in = [canonical] * k
            self.codecs_out = [canonical] * k
        elif mode == "shared_struct":
            self.codecs_in = [canonical] * k
            self.codecs_out = [canonical] * k
        elif mode == "private_random":
            self.codecs_in = [random_codebook(n, self.d, seed=2000 + seed * 131 + j) for j in range(k)]
            self.codecs_out = [random_codebook(n, self.d, seed=3000 + seed * 137 + j) for j in range(k)]
        elif mode == "private_frame":
            self.codecs_in, self.codecs_out = [], []
            for j in range(k):
                r = random_orthogonal(self.d, seed=4000 + seed * 139 + j)
                c = canonical @ r.T
                self.codecs_in.append(c)
                self.codecs_out.append(c)
        else:
            raise ValueError(f"unknown mode {mode}")

        self.modules = [MLP(self.d, self.h) for _ in range(k)]
        self.repr_ids = [codebook_id(c) for c in self.codecs_out]
        self.canonical_id = codebook_id(canonical)
        self.compat = int(zlib.crc32(f"{task.name}|{mode}|{self.d}|{seed}".encode()) & 0xFFFF)
        self.train_info: list[dict] = []

    # ------------------------------------------------------------------
    @property
    def n_params(self) -> int:
        return int(sum(m.n_params() for m in self.modules))

    @property
    def n_params_total(self) -> int:
        """Trainable module params plus all frozen codec floats (transparency)."""
        codec_floats = sum(c.size for c in self.codecs_in) + sum(c.size for c in self.codecs_out)
        return int(self.n_params + codec_floats)

    # ------------------------------------------------------------------
    def train(self, steps: int = 2000, states: np.ndarray | None = None,
              label_noise: float = 0.0, lr: float = 1e-3, seed: int = 0,
              batch: int = 32, input_noise: float = 0.0) -> list[dict]:
        from train import train_mlp  # local import avoids a cycle at module load

        ops = self.task.ops_array()
        states = np.arange(self.task.n_states) if states is None else np.asarray(states, dtype=np.int64)
        rng = np.random.default_rng(seed + 77)
        infos = []
        for k, module in enumerate(self.modules):
            x = torch.tensor(self.codecs_in[k][states], dtype=torch.float32)
            targets = ops[k][states].copy()
            if label_noise > 0:
                flip = rng.random(len(targets)) < label_noise
                targets[flip] = rng.integers(0, self.task.n_states, size=int(flip.sum()))
            y = torch.tensor(self.codecs_out[k][targets], dtype=torch.float32)
            info = train_mlp(module, x, y, steps=steps, batch=batch, lr=lr,
                             seed=seed * 1000 + k, input_noise=input_noise)
            info["module"] = k
            infos.append(info)
        self.train_info = infos
        return infos

    def module_accuracy(self, states: np.ndarray | None = None) -> list[float]:
        ops = self.task.ops_array()
        states = np.arange(self.task.n_states) if states is None else np.asarray(states, dtype=np.int64)
        out = []
        for k, module in enumerate(self.modules):
            with torch.no_grad():
                x = torch.tensor(self.codecs_in[k][states], dtype=torch.float32)
                y = module(x).numpy()
            pred = nearest_code(self.codecs_out[k], y)
            out.append(float(np.mean(pred == ops[k][states])))
        return out

    # ------------------------------------------------------------------
    def _decode(self, x: np.ndarray, ops_at_t: np.ndarray, use_canonical: bool) -> np.ndarray:
        pred = np.empty(x.shape[0], dtype=np.int64)
        for k in range(self.task.n_ops):
            idx = np.where(ops_at_t == k)[0]
            if idx.size == 0:
                continue
            code = self.canonical if use_canonical else self.codecs_out[k]
            pred[idx] = nearest_code(code, x[idx])
        return pred

    def _channel(self, x: torch.Tensor, ops_at_t: np.ndarray, quant: str | None,
                 noise: float, snap: bool, gen: torch.Generator) -> torch.Tensor:
        if noise > 0:
            x = x + noise * torch.randn(x.shape, generator=gen)
        if quant is not None and quant != "fp32":
            arr = x.numpy()
            for k in range(self.task.n_ops):
                idx = np.where(ops_at_t == k)[0]
                if idx.size == 0:
                    continue
                if quant == "discrete":
                    arr[idx] = quantize_dequantize(arr[idx], "discrete", self.codecs_out[k])
                else:
                    arr[idx] = quantize_dequantize(arr[idx], quant, None)
            x = torch.tensor(arr, dtype=torch.float32)
        if snap:
            arr = x.numpy()
            for k in range(self.task.n_ops):
                idx = np.where(ops_at_t == k)[0]
                if idx.size == 0:
                    continue
                arr[idx] = self.codecs_out[k][nearest_code(self.codecs_out[k], arr[idx])]
            x = torch.tensor(arr, dtype=torch.float32)
        return x

    def run_batch(self, programs: np.ndarray, starts: np.ndarray,
                  adapters: dict | None = None, quant: str | None = None,
                  noise: float = 0.0, snap: bool = False, noise_seed: int = 0,
                  collect_hops: bool = True) -> dict:
        """Run a batch of programs. The runtime sees only programs, start codes and modules.

        adapters: {"in": [adapter|None]*K, "out": [adapter|None]*K, "canonical": C}
        Returns final payloads, decoded final states, and (optionally) per-hop decodes.
        """
        programs = np.asarray(programs, dtype=np.int64)
        starts = np.asarray(starts, dtype=np.int64)
        b, length = programs.shape
        k_count = self.task.n_ops
        gen = torch.Generator().manual_seed(int(noise_seed))
        use_adapters = adapters is not None
        hop_pred = np.zeros((b, length), dtype=np.int64) if collect_hops else None

        if use_adapters:
            canonical = adapters["canonical"]
            x = torch.tensor(canonical[starts], dtype=torch.float32)
        else:
            x = torch.zeros(b, self.d, dtype=torch.float32)
            for k in range(k_count):
                idx = np.where(programs[:, 0] == k)[0]
                if idx.size:
                    x[idx] = torch.tensor(self.codecs_in[k][starts[idx]], dtype=torch.float32)

        for t in range(length):
            ops_t = programs[:, t]
            if use_adapters:
                for k in range(k_count):
                    idx = np.where(ops_t == k)[0]
                    if idx.size == 0:
                        continue
                    with torch.no_grad():
                        x[idx] = adapters["in"][k](x[idx])
            new_x = x.clone()
            for k in range(k_count):
                idx = np.where(ops_t == k)[0]
                if idx.size == 0:
                    continue
                with torch.no_grad():
                    new_x[idx] = self.modules[k](x[idx])
            x = new_x
            x = self._channel(x, ops_t, quant, noise, False, gen)
            if use_adapters:
                for k in range(k_count):
                    idx = np.where(ops_t == k)[0]
                    if idx.size == 0:
                        continue
                    with torch.no_grad():
                        x[idx] = adapters["out"][k](x[idx])
                if snap:
                    arr = x.numpy()
                    arr = adapters["canonical"][nearest_code(adapters["canonical"], arr)]
                    x = torch.tensor(arr, dtype=torch.float32)
            elif snap:
                arr = x.numpy()
                for k in range(k_count):
                    idx = np.where(ops_t == k)[0]
                    if idx.size == 0:
                        continue
                    arr[idx] = self.codecs_out[k][nearest_code(self.codecs_out[k], arr[idx])]
                x = torch.tensor(arr, dtype=torch.float32)
            if collect_hops:
                hop_pred[:, t] = self._decode(x.numpy(), ops_t, use_canonical=use_adapters)

        arr = x.numpy()
        if use_adapters:
            pred = nearest_code(adapters["canonical"], arr)
        else:
            pred = self._decode(arr, programs[:, -1], use_canonical=False)
        return {"final_payload": arr, "pred": pred, "hop_pred": hop_pred,
                "repr_ids": self.repr_ids, "compat": self.compat}
