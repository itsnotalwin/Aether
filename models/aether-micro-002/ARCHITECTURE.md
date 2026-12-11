# AETHER-M002 architecture specification

Status: candidate/control definitions are implemented before the frozen run configuration is written. Exact widths selected for ±5% parameter matching are recorded in `config.json` and mechanically checked by tests/evaluation.

Shared conventions for every neural model:

- Fixed UTF-8 byte vocabulary, ids 0–255, no special tokens.
- Context length 128; `forward(ids[B,T]) -> logits[B,T,256]`, where position `t` predicts byte `t+1`.
- Byte embedding initialized N(0, 0.02²) (the M001 init fix is retained).
- CPU-only execution; no pretrained weights; no PRRT/learned router.
- Parameter counts are trainable parameters. Parameter matching is reported separately from approximate multiply-accumulate operations per predicted position; architecture comparisons do not conflate the two.

## M2 — AETHER-Micro-002 (dilated modular candidate)

A fixed-composition modular residual network with dilated depthwise causal convolutions.

- Shared learned byte embedding, tied to the output head.
- Six pre-LayerNorm residual blocks, executed in fixed order.
- Each block uniformly averages three independently parameterized modules:
  1. pointwise FFN (`d -> d`, GELU, `d -> d`),
  2. dilated depthwise causal convolution + pointwise projection,
  3. identity.
- Dilations cycle `1, 2, 4, 8, 16, 32`; kernel size 3 (`k=3`). For a stack of dilated causal convolutions, receptive field is `1 + sum_i (k_i - 1) * dilation_i = 1 + 2*(1+2+4+8+16+32) = 127`. Including the current byte, the top position can access bytes `t-126..t`; for a 128-byte training context this covers every position available to the final prediction. The pointwise FFNs do not expand temporal reach. This is the theoretical receptive field only; learned use is measured experimentally in `src/context_eval.py`.
- Final LayerNorm -> tied byte head.
- No routing and no learned module selection: composition is fixed and documented, retaining strict M001 separation from failed PRRT.

## GRU-PM — parameter-near-matched conventional GRU

Learned byte embedding -> one-layer GRU (`batch_first`) -> untied linear head to 256 bytes. Width/depth are selected in the frozen config to place total trainable parameters within ±5% of M2 where the available discrete GRU dimensions permit. A one-layer GRU is used for a clean conventional control at this size; M001's two-layer GRU is additionally evaluated as the historical M001 architecture control.

## CONV-PM — conventional causal-conv control

Embedding (tied head) -> six pre-LayerNorm residual blocks -> final LayerNorm. Each block contains one dilated depthwise causal convolution module (`d->d` pointwise mixing inside that module) followed by one pointwise FFN, in fixed serial order. It uses the same dilations/kernel and therefore the same theoretical receptive field as M2, but without M2's uniform-average three-module block composition. This is the principal control for attributing any M2 effect to modular composition rather than dilation alone.

## TRF-PM — small causal Transformer control

Embedding + learned absolute position embedding (128 positions) -> pre-LN Transformer blocks with causal multi-head self-attention and pointwise FFNs -> final LayerNorm -> tied head. Width/head count/layers/FFN expansion are selected in the frozen config for parameter-near matching. Attention gives every position theoretical access to all earlier positions in the 128-byte window; learned context use is still measured rather than assumed.

## M001 — historical architecture controls

- M001 Micro: original 150,400-parameter, 9-byte-receptive-field modular model, imported/reimplemented unchanged in spirit for trajectory comparison; its previously trained 1M checkpoints are historical evidence, and fresh runs (if included in the frozen matrix) use fresh M002 splits/streaming.
- M001 GRU: original 263,936-parameter two-layer GRU for historical comparison.

These controls answer "did M002 improve over M001 under M002's protocol?" They are not treated as fresh final-test evidence for M001's old Frankenstein split.

## Statistical controls

Unigram, bigram, trigram, and interpolated n-gram models are fit only on training documents (or the streamed training prefix used for the formal comparison, as documented in results). Smoothing/interpolation weights are frozen in `config.json`; no test-set tuning.

## Causality and receptive-field verification

Tests assert future-byte invariance for every neural architecture. A dedicated impulse test verifies M2 path reach: with dilations 1..32 and kernel 3 stacked, changing the earliest byte of a 128-byte window can change the final-position hidden representation (before head training influence, this is a connectivity check using non-degenerate random weights). Empirical context use is separately measured by fixed-target BPB at context limits 9/16/32/64/128 and by retrieval/copying probes.
