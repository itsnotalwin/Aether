# .github — CONTEXT

Purpose: project automation configuration, reviewed alongside the AETHER research code.

Key files: `workflows/` holds manually invoked CI checks. No scheduled or automatic training.

Connections: M003 code and regression tests live under `models/aether-micro-003/`; configuration must not change its frozen training/evaluation protocol.

Change and verify: inspect YAML, confirm read-only token permissions and bounded timeouts, review the PR, and run manually only after explicit owner approval. Do not publish model weights or raw checkpoints.