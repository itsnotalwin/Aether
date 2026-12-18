# models — CONTEXT

Houses trainable language-model deliverables. Unlike `experiments/` (isolated architecture probes), `models/` holds models with learned weights meant to be loaded and run.

- `aether-micro/` — AETHER-M001: M0 GRU baseline + M1 AETHER-Micro modular LM, byte-level, trained from scratch on public-domain text. See `aether-micro/CONTEXT.md`, `aether-micro/ARCHITECTURE.md`, `aether-micro/HANDOFF.md`.
- `aether-micro-002/` — AETHER-M002: longer-context dilated modular candidate with parameter-matched GRU/conv/Transformer controls, genuine streaming data, reliable checkpoints, and context-utilization evaluation. See `aether-micro-002/CONTEXT.md`, `aether-micro-002/ARCHITECTURE.md`, `aether-micro-002/HANDOFF.md`.
