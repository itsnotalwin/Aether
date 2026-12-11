"""AETHER-M001 models: M0 conventional GRU baseline and M1 AETHER-Micro.

Both models: byte-level autoregressive LM, vocab 256 (byte values 0-255),
forward(ids[B,T]) -> logits[B,T,256] where logits at t predict byte t+1.

M0: embedding -> 2-layer GRU -> linear head (not tied).
M1: shared byte embedding (tied head) -> 2 pre-LN residual blocks ->
final LN -> tied head. Each block uniformly averages 3 independently
parameterized modules (FFN / FFN-or-causal-conv / identity) and adds the
result residually. Module composition is FIXED (no router; see
ARCHITECTURE.md). Modules are slot-addressable units for future work;
v1 trains end-to-end.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB_SIZE = 256

# Embedding init std (GPT convention). The default nn.Embedding init is
# N(0, 1), which for the *tied* head in M1 produces logits with std ~16 at
# init (measured init loss 120 nats on real data vs ln(256)=5.5 uniform) and
# wastes the initial budget climbing down. std=0.02 keeps init near-uniform
# for both models. Applied symmetrically to M0 and M1.
EMBED_INIT_STD = 0.02


def _init_embedding(emb: nn.Embedding) -> nn.Embedding:
    nn.init.normal_(emb.weight, mean=0.0, std=EMBED_INIT_STD)
    return emb


class FFNModule(nn.Module):
    """Pointwise feed-forward module: d -> d -> d, GELU."""

    def __init__(self, d: int):
        super().__init__()
        self.fc1 = nn.Linear(d, d)
        self.fc2 = nn.Linear(d, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class CausalConvModule(nn.Module):
    """Depthwise causal conv (left-padded) + pointwise, GELU."""

    def __init__(self, d: int, kernel: int = 9):
        super().__init__()
        self.kernel = kernel
        self.conv = nn.Conv1d(d, d, kernel_size=kernel, groups=d)
        self.pw = nn.Linear(d, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B,T,D] -> [B,D,T], left-pad kernel-1 zeros (causal), conv, back.
        h = x.transpose(1, 2)
        h = F.pad(h, (self.kernel - 1, 0))
        h = self.conv(h)
        h = h.transpose(1, 2)
        return self.pw(F.gelu(h))


class ModuleBlock(nn.Module):
    """Pre-LN residual block: x + mean(modules(LN(x))). Fixed uniform combining."""

    def __init__(self, d: int, module_kinds: tuple[str, ...], conv_kernel: int = 9):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.module_kinds = module_kinds
        mods: dict[str, nn.Module] = {}
        for i, kind in enumerate(module_kinds):
            if kind == "ffn":
                mods[f"m{i}_ffn"] = FFNModule(d)
            elif kind == "conv":
                mods[f"m{i}_conv"] = CausalConvModule(d, kernel=conv_kernel)
            elif kind == "identity":
                mods[f"m{i}_identity"] = nn.Identity()
            else:
                raise ValueError(f"unknown module kind: {kind}")
        self.module_dict = nn.ModuleDict(mods)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        outs = [self.module_dict[name](h) for name in self.module_dict]
        return x + torch.stack(outs, dim=0).mean(dim=0)


class GRULanguageModel(nn.Module):
    """M0 conventional baseline."""

    def __init__(self, d_model: int = 128, n_layers: int = 2, dropout: float = 0.0):
        super().__init__()
        self.d_model = d_model
        self.embedding = _init_embedding(nn.Embedding(VOCAB_SIZE, d_model))
        self.gru = nn.GRU(
            input_size=d_model,
            hidden_size=d_model,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0.0,
        )
        self.head = nn.Linear(d_model, VOCAB_SIZE)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.embedding(x)
        h, _ = self.gru(h)
        return self.head(h)

    @property
    def arch(self) -> str:
        return "gru"


class MicroLanguageModel(nn.Module):
    """M1 AETHER-Micro: modular residual blocks, tied embedding/head."""

    # Fixed composition per config: block1 = ffn,ffn,identity; block2 = ffn,conv,identity.
    BLOCK_KINDS: tuple[tuple[str, ...], ...] = (
        ("ffn", "ffn", "identity"),
        ("ffn", "conv", "identity"),
    )

    def __init__(self, d_model: int = 128, conv_kernel: int = 9):
        super().__init__()
        self.d_model = d_model
        self.embedding = _init_embedding(nn.Embedding(VOCAB_SIZE, d_model))
        self.blocks = nn.ModuleList(
            ModuleBlock(d_model, kinds, conv_kernel=conv_kernel)
            for kinds in self.BLOCK_KINDS
        )
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.embedding(x)
        for blk in self.blocks:
            h = blk(h)
        h = self.final_norm(h)
        return F.linear(h, self.embedding.weight)

    @property
    def arch(self) -> str:
        return "micro"


def build_model(arch: str, cfg: dict) -> nn.Module:
    """cfg is the per-arch sub-dict from config.json, e.g. cfg['m0_gru']."""
    if arch == "gru":
        return GRULanguageModel(
            d_model=int(cfg.get("d_model", 128)),
            n_layers=int(cfg.get("n_layers", 2)),
            dropout=float(cfg.get("dropout", 0.0)),
        )
    if arch == "micro":
        return MicroLanguageModel(
            d_model=int(cfg.get("d_model", 128)),
            conv_kernel=int(cfg.get("conv_kernel", 9)),
        )
    raise ValueError(f"unknown arch: {arch} (expected 'gru' or 'micro')")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
