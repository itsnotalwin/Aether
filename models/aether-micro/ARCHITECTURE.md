# AETHER-Micro (AETHER-M001) — architecture specification

Version 1.0, frozen 2026-12-08 with `config.json`. Branch `research/aether-micro-001`, base commit `13603cf0060ddbddb2d2aea25d509b3d68ab71ea` (Stage D). Implementation: `src/models.py`.

Both models are byte-level autoregressive language models trained from scratch: fixed UTF-8 byte vocabulary (ids 0–255 = byte values), context length 128, next-byte cross-entropy, AdamW. No pretrained weights, no external inference. M1 exists to test whether a modular, independently parameterized block structure (the retained AETHER findings: shared representation conventions, factored representations, explicit boundaries, fixed composition) learns language end-to-end at a parameter count matched to a conventional GRU. M1's superiority is **not** assumed; Stage D showed the prior PRRT router gives no advantage at parameter parity, so M1 deliberately contains no router.

## M0 — conventional GRU baseline

- Learned byte embedding `E: 256 × d`.
- 2-layer GRU (`nn.GRU`, batch_first), hidden dim `d = 128`.
- Learned output head `d → 256` (not tied).
- Dropout 0.0 (budget is one pass over ~1M bytes; dropout would need its own tuning).

Parameters (exact counts are computed and asserted by tests; analytic values at `d=128`):

| component | params |
|---|---:|
| embedding 256×128 | 32,768 |
| GRU layer 1: 3·(128·128 + 128·128) + 6·128 | 99,072 |
| GRU layer 2: same | 99,072 |
| head 128×256 + 256 | 33,024 |
| **total** | **263,936** |

## M1 — AETHER-Micro

Design rules carried from Stage D / X002 / X003: shared learned representation conventions (one byte embedding, one hidden width everywhere); factored modules (small blocks with distinct inductive biases, each independently parameterized); explicit communication boundaries (every block reads/writes the same `d`-dim residual stream through a fixed interface; blocks are replaceable units); fixed documented composition (no learned routing, no PRRT); resource-efficient computation (blocks are small; this release trains dense end-to-end and reports actual cost — sparse/dormant-module savings are **not** claimed).

Structure (`d = 128`, 2 blocks, fixed order FFN-block then hybrid-block):

1. Byte embedding `E: 256 × 128` (shared; also the output head via weight tying — the shared convention between input and output side).
2. **Block 1 (FFN block):** pre-LayerNorm → uniform mean of 3 modules → residual add.
   - module A: pointwise FFN `128→128→128` (one hidden layer, GELU).
   - module B: pointwise FFN `128→128→128` (independently parameterized).
   - module C: identity.
3. **Block 2 (hybrid block):** pre-LayerNorm → uniform mean of 3 modules → residual add.
   - module A: FFN as above.
   - module B: depthwise causal conv (kernel 9, left-padded, GELU) + pointwise `128→128`.
   - module C: identity.
4. Final LayerNorm → tied head (`Eᵀ`) → logits over 256 bytes.

Module combination is a **fixed uniform mean** — the Stage D "uniform_dense" control was competitive (−5 pp or less vs learned routing) at a fraction of the cost, and fixed composition avoids resurrecting the failed PRRT router. Each module is independently parameterized and slot-addressable, which is what future frozen-backbone work (Section 9 of the assignment) needs; in this release they are trained jointly end-to-end.

Parameters (analytic at `d=128`):

| component | params |
|---|---:|
| embedding/head (tied) 256×128 | 32,768 |
| per-block LayerNorm 2×128 | 512 |
| FFN module: 2·(128·128) + 256 | 33,024 |
| conv module: depthwise 128·9+128 + pointwise 128·128+128 | 17,792 |
| Block 1 (2 FFN + identity): 512 + 66,048 | 66,560 |
| Block 2 (FFN + conv + identity): 512 + 33,024 + 17,792 | 51,328 |
| final LayerNorm | 256 |
| **total** | **150,400** |

(Counts verified by `count_parameters` in tests; an earlier draft of this table carried a 512-param arithmetic slip in the conv-module row — corrected 2026-12-08 before any training.)

M1 is ~57% of M0's parameters. This gap is structural, not tuned: the assignment requires both in 100k–500k and "matched as closely as practical" without buying parameters with untested width/depth changes. Both models are reported with exact counts and measured resources; no superiority claim is made from a non-equal match. (A width-matched M1 variant would need its own frozen config amendment — noted as future work, not done silently here.)

## Causality

M1 has no attention and no recurrence. It processes the 128-byte window with position-wise FFNs and a local causal conv (kernel 9, sees bytes `t-8..t`), so each position's prediction can use at most the previous 8 bytes plus its own byte. This is an honest known limitation for language modelling: M1 cannot use distant context the way the GRU hidden state can. The comparison therefore also measures this structural deficit. It is retained deliberately: AETHER-Micro v1 tests modular composition, not long-context machinery (explicitly deferred in assignment §9). If M1 fails on this axis, the report says so.

M0 (GRU) is causal by construction. M1's conv is left-padded only; a unit test asserts that changing future bytes cannot change past logits.

## What is excluded in v1 (assignment §9)

No independent/frozen module training, no module replacement experiments, no quantization, no serialized inter-module protocol, no continual learning, no browser/distributed runtime. PRRT routing, full-state codebooks, and unconstrained recurrent module chains are excluded per Stage D / X002 / X003 evidence.

## Initialization

Byte embeddings are initialized N(0, 0.02²) in both models (GPT convention, `EMBED_INIT_STD` in `src/models.py`). This was a deliberate pre-training fix, not a tuning knob: with PyTorch's default N(0,1) embedding init, M1's tied head produced logits with std ≈16 at init (measured init loss 120.3 nats/byte on real train data vs the uniform-prediction value ln 256 ≈ 5.55), wasting early steps. After the fix both models init at ≈5.53–5.54 nats. All other layers keep their default inits. Init is controlled by the run seed (`torch.manual_seed` before construction).

## Training interface

`forward(ids[B,T]) -> logits[B,T,256]`; logits at position `t` predict byte `t+1` (loss shifts internally in the trainer). Generation: seed with prompt bytes, repeatedly append argmax/sampled byte, keep last 128 bytes as context. Checkpoint: `torch.save` dict `{arch, model_config, state_dict, step, train_bytes, seed, metrics}` — trusted-local only.
