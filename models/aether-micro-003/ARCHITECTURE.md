# AETHER-M003 architecture

All models: raw UTF-8 byte vocabulary (256), context 128, shared learned byte
embedding tied to the output projection, pre-normalization, residual
connections, fixed computational composition (no routing/PRRT), CPU FP32.
forward(ids[B,T]) -> logits[B,T,256]; position t predicts byte t+1.

## AETHER-Hybrid (candidate)

embedding -> 3 local blocks -> add learned absolute position embedding ->
2 causal self-attention blocks -> final LayerNorm -> tied head.

Local block: x + pointwise(GELU(depthwise_causal_conv(LN(x)))), kernel 3,
dilations 1,2,4 (convolution receptive field 15 positions).

Attention block: x + MHA(LN(x)); x + FFN(LN(x)), 4 heads, FFN width 192,
causal scaled-dot-product attention (PyTorch SDPA is_causal=True).

Parameters: 32,768 embedding + 16,384 positions + 3x17,280 conv + 2x116,032
attention + 256 final LN = 333,312.

Dense MACs per predicted byte at T=128 (assumptions in models.py): 377,984.

## Conv control (M002-style serial dilated convolution)

embedding -> 6 x [x + conv(LN(x)); x + FFN(LN(x))] -> final LN -> tied head,
dilations 1,2,4,8,16,32, kernel 3. This reproduces M002 conv_pm exactly.
Parameters 336,384; MACs 329,984.

Receptive-field correction (M002 defect 6). The stack's theoretical receptive
field is 127 positions: output position t depends on input positions t-126..t.
A 128-byte input window therefore has one position (byte 0) outside the final
output's field; M002's claim that 127 positions "covers every position
available" was wrong. Theoretical reach is not learned use.

## Transformer control

embedding + learned absolute positions -> 2 pre-LN attention+FFN blocks, d=144,
4 heads, FFN 192 -> final LN -> tied head. Parameters 335,040; MACs 387,072.
Full 128-position attention reach.

## Parameter matching

| model | parameters | vs 335,000 |
|---|---:|---:|
| hybrid | 333,312 | -0.50% |
| conv | 336,384 | +0.41% |
| transformer | 335,040 | +0.01% |

All within 0.92% of each other; required tolerance was +/-5%.

## Compute vs parameters

Parameter matching is not compute matching. Measured CPU throughput (batch 32,
context 128, 4 threads; results/compute/benchmark.json):

| model | train bytes/s | inference bytes/s (single seq greedy) |
|---|---:|---:|
| hybrid | 40,516 | 384.8 |
| conv | 35,080 | 298.6 |
| transformer | 52,374 | 1,130.1 |

Full wall-clock results are in the evaluation report.

## Causality and reach tests

Every architecture is tested for future-byte invariance. A convolution
perturbation-frontier test verifies 3,7,15,31,63,127 positions after each
dilated block. Attention models have full-window theoretical reach. Learned
context use is measured empirically (context sweep, repeat probe, retrieval),
never inferred from theoretical reach.
