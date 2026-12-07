"""Phase D representations and baselines (frozen EXPERIMENT-PLAN.md §D).

D1 full-state codebook      — one independent vector per combination.
D2 factored representation  — shared per-register codebook (32×d), packet =
                              concatenation [code(a); code(b)]. The codec
                              performs NO transformation.
D3 learned compositional    — trainable per-register embeddings, trained
                              jointly with ONE module under a locality
                              constraint (anchor variation), then frozen.
                              Explicitly JOINTLY optimized — distinguished
                              from independently learned components in all
                              reporting.
D4 conventional baseline    — one monolithic network, same input info as
                              D2 (concatenated factored codewords + one-hot
                              op), parameter-near-matched.
D5 symbolic baseline        — exact regops formulas (no table), cost-counted.

All codecs only encode/decode. No symbolic operation lives inside any
codec; every transformation is the learned module's (D1–D4) or the declared
symbolic engine's (D5).
"""
from __future__ import annotations

import hashlib
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import regops  # noqa: E402
from codebook import normalize_rows  # noqa: E402
from packet3 import storage_bytes  # noqa: E402

torch.set_num_threads(1)

D = 16            # per-register component dim (factored packet width = 2D)
HIDDEN = 128
STEPS = 3000      # frozen Phase E per-module budget (all architectures)
LR = 1e-3


# ---------------------------------------------------------------- seeds
def repr_seed(seed: int) -> int:
    return 31000 + seed


def weight_seed(seed: int, op: int) -> int:
    return 100000 * (seed + 1) + 1000 * op + 17


def joint_seed(seed: int) -> int:
    return 770000 + 1000 * seed + 5


def replacement_seed(seed: int, op: int) -> int:
    return 9000 * 100000 + 1000 * (seed + 1) + 1000 * op + 17


def state_hash(module: nn.Module) -> str:
    h = hashlib.sha256()
    for p in module.parameters():
        h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------- D1
class FullStateCodebook:
    """1024 x (2D): one independent random vector per combination."""
    name = "D1_full_state"

    def __init__(self, seed: int):
        rng = np.random.default_rng(repr_seed(seed))
        self.table = normalize_rows(rng.standard_normal((regops.N_STATES, 2 * D))).astype(np.float64)

    def encode(self, state: int) -> np.ndarray:
        return self.table[int(state)].copy()

    def decode_state(self, vec: np.ndarray) -> int:
        scores = self.table @ np.asarray(vec, dtype=np.float64)
        return int(np.argmax(scores))

    def decode_pair(self, vec: np.ndarray) -> tuple[int, int]:
        return regops.split_state(self.decode_state(vec))

    def encode_pair(self, a: int, b: int) -> np.ndarray:
        return self.encode(regops.join_state(a, b))

    def storage_bytes(self) -> int:
        return storage_bytes(self.table)

    def repr_id(self) -> int:
        import zlib
        return zlib.crc32(np.ascontiguousarray(self.table, dtype="<f4").tobytes()) & 0xFFFFFFFF


# ---------------------------------------------------------------- D2
class FactoredCodebook:
    """Shared 32 x D per-register codebook; state packet = [code(a); code(b)]."""
    name = "D2_factored"

    def __init__(self, seed: int):
        rng = np.random.default_rng(repr_seed(seed))
        self.comp = normalize_rows(rng.standard_normal((32, D))).astype(np.float64)

    def encode_pair(self, a: int, b: int) -> np.ndarray:
        return np.concatenate([self.comp[int(a)], self.comp[int(b)]])

    def encode(self, state: int) -> np.ndarray:
        a, b = regops.split_state(state)
        return self.encode_pair(a, b)

    def decode_pair(self, vec: np.ndarray) -> tuple[int, int]:
        v = np.asarray(vec, dtype=np.float64)
        a = int(np.argmax(self.comp @ v[:D]))
        b = int(np.argmax(self.comp @ v[D:]))
        return a, b

    def decode_state(self, vec: np.ndarray) -> int:
        a, b = self.decode_pair(vec)
        return regops.join_state(a, b)

    def storage_bytes(self) -> int:
        return storage_bytes(self.comp)

    def repr_id(self) -> int:
        import zlib
        return zlib.crc32(np.ascontiguousarray(self.comp, dtype="<f4").tobytes()) & 0xFFFFFFFF


# ---------------------------------------------------------------- modules
class OpModule(nn.Module):
    """Per-operation transformation network: R^{2D} -> R^{2D}."""

    def __init__(self, in_dim: int = 2 * D, hidden: int = HIDDEN):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, in_dim)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def flops(self) -> int:
        d, h = self.fc1.in_features, self.fc1.out_features
        o = self.fc2.out_features
        return 2 * d * h + 2 * h * o


def make_module(seed: int, op: int, in_dim: int = 2 * D) -> OpModule:
    g = torch.Generator().manual_seed(weight_seed(seed, op))
    m = OpModule(in_dim)
    with torch.no_grad():
        for lin in (m.fc1, m.fc2):
            nn.init.kaiming_uniform_(lin.weight, generator=g)
            nn.init.uniform_(lin.bias, -0.1, 0.1, generator=g)
    return m


def train_op_module(codec, op: int, train_states: list[int], seed: int,
                    steps: int = STEPS) -> OpModule:
    """Local MSE training on train-partition inputs only (targets from solver)."""
    torch.manual_seed(weight_seed(seed, op))
    m = make_module(seed, op)
    opt = torch.optim.Adam(m.parameters(), lr=LR)
    x = torch.from_numpy(np.stack([codec.encode(s) for s in train_states])).float()
    answers = [regops.step(op, s) for s in train_states]
    y = torch.from_numpy(np.stack([codec.encode(t) for t in answers])).float()
    for _ in range(steps):
        opt.zero_grad()
        loss = F.mse_loss(m(x), y)
        loss.backward()
        opt.step()
    m.eval()
    return m


# ---------------------------------------------------------------- D4
class JointNet(nn.Module):
    """Monolithic baseline: [code(a); code(b); onehot(op)] -> output packet."""

    def __init__(self, in_dim: int = 2 * D + regops.N_OPS, hidden: int = HIDDEN):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, 2 * D)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def flops(self) -> int:
        d, h = self.fc1.in_features, self.fc1.out_features
        o = self.fc2.out_features
        return 2 * d * h + 2 * h * o


def train_joint(codec, split: dict, seed: int, steps: int = STEPS) -> JointNet:
    """Supervision count matched to D1/D2: STEPS full-batch steps over the
    same op×train transitions, fed through one conditioned network."""
    torch.manual_seed(joint_seed(seed))
    net = JointNet()
    g = torch.Generator().manual_seed(joint_seed(seed))
    with torch.no_grad():
        for lin in (net.fc1, net.fc2):
            nn.init.kaiming_uniform_(lin.weight, generator=g)
            nn.init.uniform_(lin.bias, -0.1, 0.1, generator=g)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    xs, ys = [], []
    for op in range(regops.N_OPS):
        for s in split["train"]:
            a, b = regops.split_state(s)
            onehot = np.zeros(regops.N_OPS, dtype=np.float64)
            onehot[op] = 1.0
            xs.append(np.concatenate([codec.encode_pair(a, b), onehot]))
            ys.append(codec.encode(regops.step(op, s)))
    x = torch.from_numpy(np.stack(xs)).float()
    y = torch.from_numpy(np.stack(ys)).float()
    for _ in range(steps):
        opt.zero_grad()
        loss = F.mse_loss(net(x), y)
        loss.backward()
        opt.step()
    net.eval()
    return net


# ---------------------------------------------------------------- D3
class LearnedFactored:
    """Trainable per-register embeddings with a locality constraint.

    Protocol (frozen): embeddings E (32×D, shared by both registers) are
    trained JOINTLY with a single probe module on op 0 with register B held
    at anchor values {0, 7} while A varies over all 32 values, and register
    A held at anchors {0, 7} while B varies — i.e. each embedding row is
    only ever trained in those anchored contexts. Embeddings are then
    FROZEN and per-op modules train on top. This is a jointly optimized
    representation; results label it as such.
    """
    name = "D3_learned_factored_joint"

    def __init__(self, seed: int):
        self.seed = seed
        g = torch.Generator().manual_seed(repr_seed(seed))
        emb = torch.empty(32, D)
        nn.init.normal_(emb, mean=0.0, std=1.0, generator=g)
        self.emb = nn.Parameter(torch.from_numpy(np.ascontiguousarray(normalize_rows(emb.numpy()))).float())
        self.probe = OpModule()
        self.trained = False

    def _encode_torch(self, a_idx: torch.Tensor, b_idx: torch.Tensor) -> torch.Tensor:
        rows = F.normalize(self.emb.float(), dim=1)
        return torch.cat([rows[a_idx], rows[b_idx]], dim=1)

    def fit_local(self, steps: int = 1500) -> float:
        """Joint probe training under the anchor locality constraint."""
        torch.manual_seed(joint_seed(self.seed))
        opt = torch.optim.Adam(list(self.probe.parameters()) + [self.emb], lr=LR)
        anchors = [0, 7]
        pairs = []
        for a in range(32):
            for b in anchors:
                pairs.append((a, b))
        for b in range(32):
            for a in anchors:
                pairs.append((a, b))
        pairs = sorted(set(pairs))
        a_idx = torch.tensor([p[0] for p in pairs], dtype=torch.long)
        b_idx = torch.tensor([p[1] for p in pairs], dtype=torch.long)
        targets = []
        with torch.no_grad():
            rows = F.normalize(self.emb.detach().float(), dim=1)
            for (a, b) in pairs:
                ta, tb = regops.step_pair(0, a, b)
                targets.append(torch.cat([rows[ta], rows[tb]]))
        y = torch.stack(targets)
        loss0 = float("nan")
        for _ in range(steps):
            opt.zero_grad()
            x = self._encode_torch(a_idx, b_idx)
            loss = F.mse_loss(self.probe(x), y)
            loss.backward()
            opt.step()
            loss0 = float(loss.detach())
        self.trained = True
        with torch.no_grad():
            self.comp = F.normalize(self.emb, dim=1).numpy().astype(np.float64)
        return loss0

    # codec interface identical to D2 once frozen
    def encode_pair(self, a: int, b: int) -> np.ndarray:
        return np.concatenate([self.comp[int(a)], self.comp[int(b)]])

    def encode(self, state: int) -> np.ndarray:
        a, b = regops.split_state(state)
        return self.encode_pair(a, b)

    def decode_pair(self, vec: np.ndarray) -> tuple[int, int]:
        v = np.asarray(vec, dtype=np.float64)
        a = int(np.argmax(self.comp @ v[:D]))
        b = int(np.argmax(self.comp @ v[D:]))
        return a, b

    def decode_state(self, vec: np.ndarray) -> int:
        a, b = self.decode_pair(vec)
        return regops.join_state(a, b)

    def storage_bytes(self) -> int:
        return storage_bytes(self.comp)

    def repr_id(self) -> int:
        import zlib
        return zlib.crc32(np.ascontiguousarray(self.comp, dtype="<f4").tobytes()) & 0xFFFFFFFF


# ---------------------------------------------------------------- D5
class SymbolicEngine:
    """Exact formulas (regops.step). No transition table anywhere."""

    name = "D5_symbolic"

    def encode_pair(self, a: int, b: int) -> np.ndarray:
        # Emit a factored packet using the D2-shaped byte layout costed by
        # the caller (identity bytes); the engine itself stores nothing.
        return np.concatenate([np.eye(D, dtype=np.float64)[int(a) % D],
                               np.eye(D, dtype=np.float64)[int(b) % D]])

    def apply(self, op: int, state: int) -> int:
        return regops.step(op, state)

    def storage_bytes(self) -> int:
        return regops.symbolic_storage_bytes()["constants_bytes"]


def param_bytes(module: nn.Module, dtype_size: int = 4) -> int:
    """Storage of learned params at their actual dtype size (fp32 = 4 B)."""
    total = 0
    for p in module.parameters():
        total += int(p.numel()) * int(p.detach().cpu().numpy().dtype.itemsize)
    return total
