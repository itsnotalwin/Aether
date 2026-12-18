"""AETHER-M003 architectures (AETHER-Hybrid + matched controls).

All models share one interface: forward(ids[B,T]) -> logits[B,T,256], where
logits at position t predict byte t+1. Vocabulary is raw UTF-8 bytes
(ids 0..255). No model uses a learned router, PRRT, pretrained weights,
symbolic retrieval, or external calls; every answer is produced by learned
neural weights.

Primary architectures (parameter-matched, context length 128):

  hybrid      AETHER-Hybrid: shared learned byte embedding + learned absolute
              position embedding (added before attention only) -> three
              pre-LN local dilated causal-convolution blocks (dilations 1,2,4)
              -> two pre-LN causal self-attention blocks -> final LayerNorm ->
              tied byte head. Local convolution models short linguistic
              patterns; attention can retrieve distant earlier bytes.
  conv        M002-style serial dilated convolution control: embedding -> six
              pre-LN blocks of (dilated depthwise causal conv + pointwise
              projection) then (pointwise FFN) -> final LayerNorm -> tied head.
              Same dilation stack as M002's conv_pm (1,2,4,8,16,32).
  transformer conventional causal Transformer control: embedding + learned
              absolute positions -> two pre-LN causal self-attention+FFN
              blocks -> final LayerNorm -> tied head (M002-equivalent).

Parameter accounting (trainable parameters, exact):

  hybrid      333,312   (-0.50% vs 335,000 target)
  conv        336,384   (+0.41%)
  transformer 335,040   (+0.01%)
  spread between primary models: 0.92% of the largest -> within +/-5%, tighter
  than +/-1% across the three primary architectures.

Receptive-field honesty: the serial/dilated convolution stack has a
theoretical receptive field of 127 positions, i.e. the final output position
sees input positions t-126..t. For a 128-byte input window that is 127 of the
128 input positions: the first byte (position 0) is NOT visible at the final
position. The hybrid and transformer attention blocks can attend to all
earlier positions (128 of 128), so their theoretical context coverage is the
full window. Theoretical reach is never treated as demonstrated use; learned
use is measured separately in evaluation.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB_SIZE = 256
EMBED_INIT_STD = 0.02
DEFAULT_CONTEXT_LEN = 128
PARAM_TARGET = 335_000
PRIMARY_ARCHS = ("hybrid", "conv", "transformer")

# Frozen per-architecture configuration. Kept here (and mirrored in
# config.json) so builds are reproducible even when called directly.
ARCH_CONFIGS: dict[str, dict] = {
    "hybrid": {
        "d_model": 128,
        "conv_dilations": [1, 2, 4],
        "conv_kernel": 3,
        "attn_layers": 2,
        "n_heads": 4,
        "ff_hidden": 192,
        "context_len": 128,
        "use_position_embedding": True,
    },
    "conv": {
        "d_model": 128,
        "dilations": [1, 2, 4, 8, 16, 32],
        "conv_kernel": 3,
        "context_len": 128,
    },
    "transformer": {
        "d_model": 144,
        "n_layers": 2,
        "n_heads": 4,
        "ff_hidden": 192,
        "context_len": 128,
        "use_position_embedding": True,
    },
}


def _init_embedding(emb: nn.Embedding) -> nn.Embedding:
    nn.init.normal_(emb.weight, mean=0.0, std=EMBED_INIT_STD)
    return emb


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Shared modules
# ---------------------------------------------------------------------------

class FFNModule(nn.Module):
    """Pointwise d -> hidden -> d FFN with GELU."""

    def __init__(self, d: int, hidden: int | None = None):
        super().__init__()
        h = int(hidden or d)
        self.fc1 = nn.Linear(d, h)
        self.fc2 = nn.Linear(h, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class DilatedCausalConvModule(nn.Module):
    """Depthwise dilated causal convolution (left-padded) + pointwise projection."""

    def __init__(self, d: int, kernel: int = 3, dilation: int = 1):
        super().__init__()
        self.kernel = int(kernel)
        self.dilation = int(dilation)
        self.conv = nn.Conv1d(d, d, kernel_size=self.kernel,
                              dilation=self.dilation, groups=d)
        self.pw = nn.Linear(d, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B,T,D] -> [B,D,T]; left-pad only, preserving causality.
        h = x.transpose(1, 2)
        pad = (self.kernel - 1) * self.dilation
        h = F.pad(h, (pad, 0))
        h = self.conv(h)
        h = h.transpose(1, 2)
        return self.pw(F.gelu(h))


class ConvResidualBlock(nn.Module):
    """M002 ConvBlock: x + conv(LN(x)); x + FFN(LN(x))."""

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


class LocalConvBlock(nn.Module):
    """Hybrid local block: x + conv(LN(x)). Cheap; no FFN sublayer."""

    def __init__(self, d: int, dilation: int, kernel: int = 3):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.conv = DilatedCausalConvModule(d, kernel=kernel, dilation=dilation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv(self.norm(x))


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with a fused QKV projection."""

    def __init__(self, d: int, n_heads: int):
        super().__init__()
        if d % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.d = int(d)
        self.n_heads = int(n_heads)
        self.head_dim = d // n_heads
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        qkv = self.qkv(x).view(b, t, 3, self.n_heads, self.head_dim)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
        # [B,H,T,hd] for scaled_dot_product_attention
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=None,
                                           dropout_p=0.0, is_causal=True)
        y = y.transpose(1, 2).reshape(b, t, d)
        return self.out(y)


class AttentionResidualBlock(nn.Module):
    """Pre-LN causal attention sublayer + pre-LN FFN sublayer."""

    def __init__(self, d: int, n_heads: int, ff_hidden: int | None = None):
        super().__init__()
        self.norm1 = nn.LayerNorm(d)
        self.attn = CausalSelfAttention(d, n_heads)
        self.norm2 = nn.LayerNorm(d)
        self.ffn = FFNModule(d, hidden=ff_hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

class HybridLanguageModel(nn.Module):
    """AETHER-Hybrid: local convolution stack + causal self-attention."""

    def __init__(self, d_model: int = 128, conv_dilations=(1, 2, 4),
                 conv_kernel: int = 3, attn_layers: int = 2, n_heads: int = 4,
                 ff_hidden: int = 192, context_len: int = DEFAULT_CONTEXT_LEN,
                 use_position_embedding: bool = True):
        super().__init__()
        self.d_model = int(d_model)
        self.conv_dilations = tuple(int(d) for d in conv_dilations)
        self.conv_kernel = int(conv_kernel)
        self.attn_layers = int(attn_layers)
        self.n_heads = int(n_heads)
        self.context_len = int(context_len)
        self.use_position_embedding = bool(use_position_embedding)
        self.embedding = _init_embedding(nn.Embedding(VOCAB_SIZE, self.d_model))
        self.conv_blocks = nn.ModuleList(
            LocalConvBlock(self.d_model, dilation=dil, kernel=self.conv_kernel)
            for dil in self.conv_dilations
        )
        if self.use_position_embedding:
            self.pos_embedding = nn.Embedding(self.context_len, self.d_model)
            nn.init.normal_(self.pos_embedding.weight, mean=0.0, std=EMBED_INIT_STD)
        else:
            self.pos_embedding = None
        self.attn_blocks = nn.ModuleList(
            AttentionResidualBlock(self.d_model, self.n_heads, hidden_ff(ff_hidden))
            for _ in range(self.attn_layers)
        )
        self.final_norm = nn.LayerNorm(self.d_model)

    @property
    def arch(self) -> str:
        return "hybrid"

    @property
    def conv_receptive_field(self) -> int:
        return 1 + sum((self.conv_kernel - 1) * d for d in self.conv_dilations)

    @property
    def theoretical_context_positions(self) -> int:
        # Attention reaches every earlier position, so the full window.
        return self.context_len

    def _position_embedding(self, h: torch.Tensor) -> torch.Tensor:
        if self.pos_embedding is None:
            return h
        t = h.size(1)
        if t > self.context_len:
            raise ValueError(f"context {t} exceeds trained positions {self.context_len}")
        return h + self.pos_embedding(torch.arange(t, device=h.device)).unsqueeze(0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = x.size(1)
        if t > self.context_len:
            raise ValueError(f"context {t} exceeds trained positions {self.context_len}")
        h = self.embedding(x)
        for blk in self.conv_blocks:
            h = blk(h)
        h = self._position_embedding(h)
        for blk in self.attn_blocks:
            h = blk(h)
        h = self.final_norm(h)
        return F.linear(h, self.embedding.weight)


class ConvSerialLanguageModel(nn.Module):
    """M002-style serial dilated causal convolution control."""

    def __init__(self, d_model: int = 128,
                 dilations=(1, 2, 4, 8, 16, 32), conv_kernel: int = 3,
                 context_len: int = DEFAULT_CONTEXT_LEN):
        super().__init__()
        self.d_model = int(d_model)
        self.dilations = tuple(int(d) for d in dilations)
        self.conv_kernel = int(conv_kernel)
        self.context_len = int(context_len)
        self.embedding = _init_embedding(nn.Embedding(VOCAB_SIZE, self.d_model))
        self.blocks = nn.ModuleList(
            ConvResidualBlock(self.d_model, dilation=dil, kernel=self.conv_kernel)
            for dil in self.dilations
        )
        self.final_norm = nn.LayerNorm(self.d_model)

    @property
    def arch(self) -> str:
        return "conv"

    @property
    def conv_receptive_field(self) -> int:
        return 1 + sum((self.conv_kernel - 1) * d for d in self.dilations)

    @property
    def theoretical_context_positions(self) -> int:
        # 127 positions (t-126..t); the first byte of a 128-byte window is
        # outside the final position's receptive field.
        return min(self.context_len, self.conv_receptive_field)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = x.size(1)
        if t > self.context_len:
            raise ValueError(f"context {t} exceeds trained positions {self.context_len}")
        h = self.embedding(x)
        for blk in self.blocks:
            h = blk(h)
        h = self.final_norm(h)
        return F.linear(h, self.embedding.weight)


class TransformerLanguageModel(nn.Module):
    """Conventional causal Transformer control (M002-equivalent width)."""

    def __init__(self, d_model: int = 144, n_layers: int = 2, n_heads: int = 4,
                 ff_hidden: int = 192, context_len: int = DEFAULT_CONTEXT_LEN,
                 use_position_embedding: bool = True):
        super().__init__()
        self.d_model = int(d_model)
        self.n_layers = int(n_layers)
        self.n_heads = int(n_heads)
        self.context_len = int(context_len)
        self.use_position_embedding = bool(use_position_embedding)
        self.embedding = _init_embedding(nn.Embedding(VOCAB_SIZE, self.d_model))
        if self.use_position_embedding:
            self.pos_embedding = nn.Embedding(self.context_len, self.d_model)
            nn.init.normal_(self.pos_embedding.weight, mean=0.0, std=EMBED_INIT_STD)
        else:
            self.pos_embedding = None
        self.blocks = nn.ModuleList(
            AttentionResidualBlock(self.d_model, self.n_heads, ff_hidden)
            for _ in range(self.n_layers)
        )
        self.final_norm = nn.LayerNorm(self.d_model)

    @property
    def arch(self) -> str:
        return "transformer"

    @property
    def theoretical_context_positions(self) -> int:
        return self.context_len

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = x.size(1)
        if t > self.context_len:
            raise ValueError(f"context {t} exceeds trained positions {self.context_len}")
        h = self.embedding(x)
        if self.pos_embedding is not None:
            h = h + self.pos_embedding(torch.arange(t, device=x.device)).unsqueeze(0)
        for blk in self.blocks:
            h = blk(h)
        h = self.final_norm(h)
        return F.linear(h, self.embedding.weight)


def hidden_ff(value) -> int | None:
    return int(value) if value else None


def build_model(arch: str, cfg: dict | None = None) -> nn.Module:
    """Build one of the three primary architectures from a config dict."""
    cfg = dict(ARCH_CONFIGS.get(arch, {}) if cfg is None else cfg)
    if arch == "hybrid":
        return HybridLanguageModel(
            d_model=int(cfg.get("d_model", 128)),
            conv_dilations=tuple(cfg.get("conv_dilations", (1, 2, 4))),
            conv_kernel=int(cfg.get("conv_kernel", 3)),
            attn_layers=int(cfg.get("attn_layers", 2)),
            n_heads=int(cfg.get("n_heads", 4)),
            ff_hidden=int(cfg.get("ff_hidden", 192)),
            context_len=int(cfg.get("context_len", DEFAULT_CONTEXT_LEN)),
            use_position_embedding=bool(cfg.get("use_position_embedding", True)),
        )
    if arch == "conv":
        return ConvSerialLanguageModel(
            d_model=int(cfg.get("d_model", 128)),
            dilations=tuple(cfg.get("dilations", (1, 2, 4, 8, 16, 32))),
            conv_kernel=int(cfg.get("conv_kernel", 3)),
            context_len=int(cfg.get("context_len", DEFAULT_CONTEXT_LEN)),
        )
    if arch == "transformer":
        return TransformerLanguageModel(
            d_model=int(cfg.get("d_model", 144)),
            n_layers=int(cfg.get("n_layers", 2)),
            n_heads=int(cfg.get("n_heads", 4)),
            ff_hidden=int(cfg.get("ff_hidden", 192)),
            context_len=int(cfg.get("context_len", DEFAULT_CONTEXT_LEN)),
            use_position_embedding=bool(cfg.get("use_position_embedding", True)),
        )
    raise ValueError(f"unknown arch: {arch}")


def theoretical_receptive_field(model: nn.Module) -> int | None:
    """Convolution-only receptive field (positions visible at the last step)."""
    rf = getattr(model, "conv_receptive_field", None)
    return int(rf) if rf is not None else None


def theoretical_context_positions(model: nn.Module) -> int:
    """Total earlier positions visible to the final position (<= context_len)."""
    return int(getattr(model, "theoretical_context_positions", 0))


def approx_macs_per_position(model: nn.Module, context_len: int = 128) -> int | None:
    """Rough dense MACs per predicted byte (accounting aid, not a profile).

    Assumptions: matrix multiplies count one MAC per multiply-accumulate;
    embedding gathers, normalization, GELU, softmax, and biases are excluded;
    attention score/weighted-sum cost is 2*T*d_model per layer at T =
    context_len. Depthwise convolution taps ARE counted (d*kernel per block).
    """
    t = int(context_len)
    if isinstance(model, HybridLanguageModel):
        d = model.d_model
        conv = sum(d * model.conv_kernel + d * d for _ in model.conv_dilations)
        attn = 0
        for blk in model.attn_blocks:
            h = blk.ffn.fc1.out_features
            attn += 3 * d * d + d * d + 2 * d * h + 2 * t * d
        return int(conv + attn + VOCAB_SIZE * d)
    if isinstance(model, ConvSerialLanguageModel):
        d = model.d_model
        per = d * model.conv_kernel + d * d + 2 * d * d  # conv pw + FFN
        return int(len(model.dilations) * per + VOCAB_SIZE * d)
    if isinstance(model, TransformerLanguageModel):
        d = model.d_model
        per = 0
        for blk in model.blocks:
            h = blk.ffn.fc1.out_features
            per += 3 * d * d + d * d + 2 * d * h + 2 * t * d
        return int(per + VOCAB_SIZE * d)
    return None


def architecture_report(context_len: int = 128) -> dict:
    """Exact parameter/compute/reach facts for every primary architecture."""
    out: dict = {"parameter_target": PARAM_TARGET, "context_len": context_len,
                 "architectures": {}}
    counts = {}
    for arch in PRIMARY_ARCHS:
        cfg = dict(ARCH_CONFIGS[arch])
        model = build_model(arch, cfg)
        n = count_parameters(model)
        counts[arch] = n
        out["architectures"][arch] = {
            "model_config": cfg,
            "parameters": n,
            "conv_receptive_field": theoretical_receptive_field(model),
            "theoretical_context_positions": theoretical_context_positions(model),
            "approx_macs_per_position": approx_macs_per_position(
                model, context_len=context_len),
            "weight_bytes_fp32": n * 4,
            "note": ("convolution: final position sees 127 of 128 input "
                     "positions (first byte not visible)"
                     if arch == "conv" else
                     "attention: final position can attend to all earlier "
                     "positions in the 128-byte window"),
        }
    target = PARAM_TARGET
    out["parameter_spread_vs_target"] = {
        a: (counts[a] - target) / target for a in PRIMARY_ARCHS}
    mx, mn = max(counts.values()), min(counts.values())
    out["max_pairwise_parameter_spread_fraction"] = (mx - mn) / mn
    return out


if __name__ == "__main__":
    import json
    print(json.dumps(architecture_report(), indent=2))
