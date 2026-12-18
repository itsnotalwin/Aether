"""AETHER-M002 architectures.

All models share the M001 interface: forward(ids[B,T]) -> logits[B,T,256],
where logits at position t predict byte t+1. Vocabulary is raw UTF-8 bytes
(ids 0..255). No model uses a learned router, PRRT, pretrained weights, or
external calls.

Architectures:
  micro2           AETHER-Micro-002: fixed uniform-average modular residual
                   blocks with dilated depthwise causal convolutions.
  gru_pm           parameter-near-matched conventional GRU control.
  conv_pm          conventional serial dilated causal-conv control (same
                   dilation stack/receptive field as micro2, no modular
                   uniform-average composition).
  transformer_pm   small causal Transformer control.
  micro1           unchanged M001 AETHER-Micro (historical control).
  gru1             unchanged M001 two-layer GRU (historical control).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB_SIZE = 256
EMBED_INIT_STD = 0.02
DEFAULT_CONTEXT_LEN = 128


def _init_embedding(emb: nn.Embedding) -> nn.Embedding:
    nn.init.normal_(emb.weight, mean=0.0, std=EMBED_INIT_STD)
    return emb


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Shared modules
# ---------------------------------------------------------------------------

class FFNModule(nn.Module):
    """Pointwise d -> hidden -> d FFN."""

    def __init__(self, d: int, hidden: int | None = None):
        super().__init__()
        h = hidden or d
        self.fc1 = nn.Linear(d, h)
        self.fc2 = nn.Linear(h, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class DilatedCausalConvModule(nn.Module):
    """Depthwise dilated causal conv (left-padded) + pointwise projection."""

    def __init__(self, d: int, kernel: int = 3, dilation: int = 1):
        super().__init__()
        self.kernel = kernel
        self.dilation = dilation
        self.conv = nn.Conv1d(d, d, kernel_size=kernel, dilation=dilation, groups=d)
        self.pw = nn.Linear(d, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B,T,D] -> [B,D,T]; left-pad only, preserving causality.
        h = x.transpose(1, 2)
        pad = (self.kernel - 1) * self.dilation
        h = F.pad(h, (pad, 0))
        h = self.conv(h)
        h = h.transpose(1, 2)
        return self.pw(F.gelu(h))

    def extra_macs_per_position(self, d: int) -> int:
        # depthwise: kernel taps per channel; pointwise: d*d.
        return d * self.kernel + d * d


class CausalConvModule9(nn.Module):
    """M001 kernel-9 depthwise causal conv module (historical control)."""

    def __init__(self, d: int, kernel: int = 9):
        super().__init__()
        self.kernel = kernel
        self.conv = nn.Conv1d(d, d, kernel_size=kernel, groups=d)
        self.pw = nn.Linear(d, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.transpose(1, 2)
        h = F.pad(h, (self.kernel - 1, 0))
        h = self.conv(h)
        h = h.transpose(1, 2)
        return self.pw(F.gelu(h))


class ModularBlock(nn.Module):
    """M002 block: x + mean(FFN(LN(x)), DilatedConv(LN(x)), LN(x))."""

    def __init__(self, d: int, dilation: int, kernel: int = 3):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.ffn = FFNModule(d)
        self.conv = DilatedCausalConvModule(d, kernel=kernel, dilation=dilation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        return x + (self.ffn(h) + self.conv(h) + h) / 3.0


class ConvBlock(nn.Module):
    """Conventional block: x + ConvBlock(LN(x)); then x + FFN(LN(x))."""

    def __init__(self, d: int, dilation: int, kernel: int = 3):
        super().__init__()
        self.norm1 = nn.LayerNorm(d)
        self.conv = DilatedCausalConvModule(d, kernel=kernel, dilation=dilation)
        self.norm2 = nn.LayerNorm(d)
        self.ffn = FFNModule(d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.conv(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class M001ModuleBlock(nn.Module):
    """Unchanged M001 block: pre-LN residual, uniform mean of named modules."""

    def __init__(self, d: int, kinds: tuple[str, ...], conv_kernel: int = 9):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        mods: dict[str, nn.Module] = {}
        for i, kind in enumerate(kinds):
            if kind == "ffn":
                mods[f"m{i}_ffn"] = FFNModule(d)
            elif kind == "conv":
                mods[f"m{i}_conv"] = CausalConvModule9(d, kernel=conv_kernel)
            elif kind == "identity":
                mods[f"m{i}_identity"] = nn.Identity()
            else:
                raise ValueError(f"unknown M001 module kind: {kind}")
        self.module_dict = nn.ModuleDict(mods)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        outs = [self.module_dict[name](h) for name in self.module_dict]
        return x + torch.stack(outs, dim=0).mean(dim=0)


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

class Micro2LanguageModel(nn.Module):
    """AETHER-Micro-002: dilated modular candidate with tied head."""

    def __init__(
        self,
        d_model: int = 128,
        dilations: tuple[int, ...] = (1, 2, 4, 8, 16, 32),
        conv_kernel: int = 3,
    ):
        super().__init__()
        self.d_model = d_model
        self.dilations = tuple(dilations)
        self.conv_kernel = conv_kernel
        self.embedding = _init_embedding(nn.Embedding(VOCAB_SIZE, d_model))
        self.blocks = nn.ModuleList(
            ModularBlock(d_model, dilation=d, kernel=conv_kernel) for d in self.dilations
        )
        self.final_norm = nn.LayerNorm(d_model)

    @property
    def receptive_field(self) -> int:
        return 1 + sum((self.conv_kernel - 1) * d for d in self.dilations)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.embedding(x)
        for blk in self.blocks:
            h = blk(h)
        h = self.final_norm(h)
        return F.linear(h, self.embedding.weight)

    @property
    def arch(self) -> str:
        return "micro2"


class ConvPMLanguageModel(nn.Module):
    """Conventional serial dilated causal-conv control, tied head."""

    def __init__(
        self,
        d_model: int = 128,
        dilations: tuple[int, ...] = (1, 2, 4, 8, 16, 32),
        conv_kernel: int = 3,
    ):
        super().__init__()
        self.d_model = d_model
        self.dilations = tuple(dilations)
        self.conv_kernel = conv_kernel
        self.embedding = _init_embedding(nn.Embedding(VOCAB_SIZE, d_model))
        self.blocks = nn.ModuleList(
            ConvBlock(d_model, dilation=d, kernel=conv_kernel) for d in self.dilations
        )
        self.final_norm = nn.LayerNorm(d_model)

    @property
    def receptive_field(self) -> int:
        return 1 + sum((self.conv_kernel - 1) * d for d in self.dilations)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.embedding(x)
        for blk in self.blocks:
            h = blk(h)
        h = self.final_norm(h)
        return F.linear(h, self.embedding.weight)

    @property
    def arch(self) -> str:
        return "conv_pm"


class GRUPMLanguageModel(nn.Module):
    """Parameter-near-matched conventional GRU control."""

    def __init__(self, d_model: int = 160, n_layers: int = 1, dropout: float = 0.0):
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
        return "gru_pm"


class TransformerPMLanguageModel(nn.Module):
    """Small causal Transformer control with tied head."""

    def __init__(
        self,
        d_model: int = 128,
        n_layers: int = 4,
        n_heads: int = 4,
        ff_hidden: int | None = None,
        context_len: int = DEFAULT_CONTEXT_LEN,
        dropout: float = 0.0,
    ):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model = d_model
        self.context_len = context_len
        self.embedding = _init_embedding(nn.Embedding(VOCAB_SIZE, d_model))
        self.pos_embedding = nn.Embedding(context_len, d_model)
        nn.init.normal_(self.pos_embedding.weight, mean=0.0, std=EMBED_INIT_STD)
        hidden = ff_hidden or (2 * d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=hidden,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = x.size(1)
        if t > self.context_len:
            raise ValueError(f"context {t} exceeds trained positions {self.context_len}")
        positions = torch.arange(t, device=x.device)
        h = self.embedding(x) + self.pos_embedding(positions).unsqueeze(0)
        mask = torch.triu(
            torch.full((t, t), float("-inf"), device=x.device, dtype=h.dtype),
            diagonal=1,
        )
        h = self.transformer(h, mask=mask)
        h = self.final_norm(h)
        return F.linear(h, self.embedding.weight)

    @property
    def arch(self) -> str:
        return "transformer_pm"


class Micro1LanguageModel(nn.Module):
    """Historical M001 AETHER-Micro (150,400 parameters at d=128)."""

    BLOCK_KINDS: tuple[tuple[str, ...], ...] = (
        ("ffn", "ffn", "identity"),
        ("ffn", "conv", "identity"),
    )

    def __init__(self, d_model: int = 128, conv_kernel: int = 9):
        super().__init__()
        self.d_model = d_model
        self.embedding = _init_embedding(nn.Embedding(VOCAB_SIZE, d_model))
        self.blocks = nn.ModuleList(
            M001ModuleBlock(d_model, kinds, conv_kernel=conv_kernel)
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
        return "micro1"


class GRU1LanguageModel(nn.Module):
    """Historical M001 two-layer GRU (263,936 parameters at d=128)."""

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
        return "gru1"


def build_model(arch: str, cfg: dict) -> nn.Module:
    """Build from the per-arch sub-dict of an M002 config."""
    cfg = dict(cfg or {})
    dilations = tuple(int(d) for d in cfg.get("dilations", (1, 2, 4, 8, 16, 32)))
    if arch == "micro2":
        return Micro2LanguageModel(
            d_model=int(cfg.get("d_model", 128)),
            dilations=dilations,
            conv_kernel=int(cfg.get("conv_kernel", 3)),
        )
    if arch in ("conv_pm", "conv"):
        return ConvPMLanguageModel(
            d_model=int(cfg.get("d_model", 128)),
            dilations=dilations,
            conv_kernel=int(cfg.get("conv_kernel", 3)),
        )
    if arch in ("gru_pm", "gru"):
        return GRUPMLanguageModel(
            d_model=int(cfg.get("d_model", 160)),
            n_layers=int(cfg.get("n_layers", 1)),
            dropout=float(cfg.get("dropout", 0.0)),
        )
    if arch in ("transformer_pm", "transformer"):
        return TransformerPMLanguageModel(
            d_model=int(cfg.get("d_model", 128)),
            n_layers=int(cfg.get("n_layers", 4)),
            n_heads=int(cfg.get("n_heads", 4)),
            ff_hidden=(int(cfg["ff_hidden"]) if cfg.get("ff_hidden") else None),
            context_len=int(cfg.get("context_len", DEFAULT_CONTEXT_LEN)),
            dropout=float(cfg.get("dropout", 0.0)),
        )
    if arch == "micro1":
        return Micro1LanguageModel(
            d_model=int(cfg.get("d_model", 128)),
            conv_kernel=int(cfg.get("conv_kernel", 9)),
        )
    if arch == "gru1":
        return GRU1LanguageModel(
            d_model=int(cfg.get("d_model", 128)),
            n_layers=int(cfg.get("n_layers", 2)),
            dropout=float(cfg.get("dropout", 0.0)),
        )
    raise ValueError(f"unknown arch: {arch}")


def approx_macs_per_trained_byte(model: nn.Module) -> int | None:
    """Rough parameter-use MACs per predicted byte for feed-forward/conv models.

    This is an accounting aid, not FLOP profiling. Recurrent and attention
    costs are reported as None / separately measured wall-clock throughput.
    Dense matrix MACs dominate for micro2/conv_pm; depthwise taps and any
    embedding gathers are excluded (documented in the evaluation report).
    """
    if isinstance(model, (Micro2LanguageModel, ConvPMLanguageModel)):
        d = model.d_model
        macs = 0
        for _ in model.dilations:
            # FFN: 2*d*d dense MACs; conv module pointwise: d*d (depthwise taps omitted).
            macs += 3 * d * d
            if isinstance(model, ConvPMLanguageModel):
                macs += 0  # same FFN+conv-pointwise inventory per block
        macs += VOCAB_SIZE * d  # tied output head
        return macs
    if isinstance(model, Micro1LanguageModel):
        d = model.d_model
        return 5 * 2 * d * d + VOCAB_SIZE * d  # populated modules only; approx.
    return None


def theoretical_receptive_field(model: nn.Module) -> int | None:
    if isinstance(model, (Micro2LanguageModel, ConvPMLanguageModel)):
        return int(model.receptive_field)  # type: ignore[attr-defined]
    if isinstance(model, Micro1LanguageModel):
        return 9
    return None


def macs_per_byte_estimate(macs: float | None) -> float | None:
    _ = math.log  # keep import used if future accounting needs it
    return macs
